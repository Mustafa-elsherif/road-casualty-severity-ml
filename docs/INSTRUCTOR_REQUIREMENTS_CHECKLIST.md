# Instructor requirements checklist

Every requirement from the assignment, mapped to its evidence and how that
evidence was checked.

**The rule applied here:** an item is marked `VERIFIED` only when the *result*
was checked, not merely that a file exists. "The notebook contains a cell that
calls `df.describe()`" is not verification; "the executed notebook contains real
`describe()` output matching the dataset" is.

Re-run every check with:

```powershell
python scripts\verify_project.py
```

| Status | Meaning |
|---|---|
| `VERIFIED` | Checked by running it, and it produced the expected result |
| `NOT VERIFIED` | Present but not independently confirmed |
| `BLOCKED` | Could not be done, with the blocker named |

---

## 1. Project title

| | |
|---|---|
| **Requirement** | A specific, professional title connected to the actual problem and dataset |
| **Evidence** | `reports/phase1_report.docx` §1; `reports/phase1_report.pdf` §1; slide 1; `README.md` |
| **Verification** | `verify_project.py` opens the .docx and asserts the string "Project Title" is present; the PDF text is extracted and searched |
| **Status** | **VERIFIED** |
| **Notes** | "Predicting the Severity of Road Casualties in Great Britain: A Data Cleansing and Preprocessing Study of DfT STATS19 Open Data (2023-2025)" |

## 2. Problem statement

| | |
|---|---|
| **Requirement** | Explain the main problem and why it matters |
| **Evidence** | Report §2 (7 paragraphs); slide 2; Notebook 01 §1; `README.md` |
| **Verification** | Section present in both .docx and .pdf; figures in it cross-checked against `outputs/tables/` |
| **Status** | **VERIFIED** |
| **Notes** | Centres on the measured finding that `isna()` reports 30 missing cells while the true figure is 1,233,635 |

## 3. Importance and affected stakeholders

| | |
|---|---|
| **Requirement** | Who is affected, who benefits |
| **Evidence** | Report §2, paragraphs "Who is affected" and "Who benefits"; slide 2 right column |
| **Verification** | Read; the supporting statistic (30.7% vs 15.9% KSI) is computed by `visualization.ksi_rate_by` and reproduced in `outputs/tables/ksi_rate_by_casualty_type.csv` |
| **Status** | **VERIFIED** |

## 4. Dataset source and link

| | |
|---|---|
| **Requirement** | Exact name, publisher, direct URL, licence |
| **Evidence** | Report §3; `docs/DATASET_SELECTION.md`; `data/raw/MANIFEST.json`; `config/config.yaml` |
| **Verification** | The URLs in the manifest are the ones the download actually used - the files were fetched from them. Licence confirmed on the gov.uk page |
| **Status** | **VERIFIED** |
| **Notes** | DfT Road Safety Data (STATS19), <https://www.gov.uk/government/statistics/road-safety-data>, Open Government Licence v3.0 |

## 5. Dataset size and structure

| | |
|---|---|
| **Requirement** | Actual rows and columns, more than 50,000 rows |
| **Evidence** | `data/raw/MANIFEST.json`; Report §3.1; Notebook 01 §5 |
| **Verification** | `download_data.py` counts newlines in each CSV; `verify_project.py` asserts casualty rows > 50,000 |
| **Status** | **VERIFIED** |
| **Notes** | **389,132 casualties** x 59 merged columns, from 306,710 collisions and 557,277 vehicles. Requirement exceeded 7.8x, and inside the preferred 100,000-500,000 band |

## 6. Complete column descriptions

| | |
|---|---|
| **Requirement** | Every column explained: meaning, type, unit, missingness, keep/transform/exclude |
| **Evidence** | `docs/DATASET_DICTIONARY.md` (62,785 characters); Report §3.3 table |
| **Verification** | `verify_project.py` iterates the 59 original column names and asserts each appears in the dictionary |
| **Status** | **VERIFIED** |
| **Notes** | Includes the publisher's official code list per coded column. Two places where the official guide leaves a label blank are marked as interpretations, not asserted |

## 7. Project objective

| | |
|---|---|
| **Requirement** | A clear, measurable objective |
| **Evidence** | Report §4 (four numbered objectives, each with a success measure and the achieved result); slide 2; Notebook 06 §6 |
| **Verification** | Notebook 06 recomputes each objective's measure from the data and prints MET/NOT MET |
| **Status** | **VERIFIED** |

## 8. `df.head()` output

| | |
|---|---|
| **Requirement** | Genuine output |
| **Evidence** | Report §5.1; Notebook 01 §6 |
| **Verification** | Produced by executing the notebook; the report table is generated from `analysis_raw.parquet` at build time |
| **Status** | **VERIFIED** |
| **Notes** | 10 of the 59 columns shown so the table stays legible; stated in the caption |

## 9. `df.info()` output

| | |
|---|---|
| **Requirement** | Genuine output |
| **Evidence** | Report §5.2; Notebook 01 §7 |
| **Verification** | Executed notebook contains the real `info()` dump; the report reproduces the dtype and non-null count for all 59 columns |
| **Status** | **VERIFIED** |

## 10. `df.describe()` output

| | |
|---|---|
| **Requirement** | Genuine output |
| **Evidence** | Report §5.3; Notebook 01 §11 |
| **Verification** | Executed notebook shows **both** the raw version (misleading) and the sentinel-excluded version, side by side |
| **Status** | **VERIFIED** |

## 11. Missing values

| | |
|---|---|
| **Requirement** | Discussed with counts |
| **Evidence** | Report §5.5; `docs/DATA_QUALITY_REPORT.md` §1; `outputs/tables/raw_missing_report.csv`; Notebook 02 §2 |
| **Verification** | `data_quality.sentinel_missing_report()` run on the full dataset; `verify_project.py` asserts 0 sentinels remain after cleaning |
| **Status** | **VERIFIED** |
| **Notes** | 30 blank cells; **1,233,605 hidden sentinel cells**; 1,233,635 true missing (5.37%) |

## 12. Duplicates

| | |
|---|---|
| **Requirement** | Discussed with counts |
| **Evidence** | Report §5.5; `outputs/tables/raw_duplicate_report.csv`; Notebook 02 §3 |
| **Verification** | `duplicate_report()` on the full dataset |
| **Status** | **VERIFIED** |
| **Notes** | 0 exact duplicates, 0 duplicate primary keys. The 82,422 repeated `collision_index` values are correct by design and explicitly explained |

## 13. Outliers

| | |
|---|---|
| **Requirement** | Discussed |
| **Evidence** | Report §5.5; `outputs/tables/raw_outlier_report.csv`; Notebook 02 §5-7 |
| **Verification** | `outlier_report()` reports IQR outliers and domain-impossible values in separate columns |
| **Status** | **VERIFIED** |
| **Notes** | 2,182 impossible engine capacities confirmed. The 142-casualty collision verified **genuine** against the casualty table, not deleted |

## 14. Target imbalance

| | |
|---|---|
| **Requirement** | Discussed where applicable |
| **Evidence** | Report §5.6; `outputs/tables/target_balance.csv`; `outputs/figures/10_target_balance.png`; Notebook 01 §14 |
| **Verification** | `target_balance_report()`; the imbalance's consequence is demonstrated by actually fitting the baseline |
| **Status** | **VERIFIED** |
| **Notes** | 21.74% KSI; 1.22% fatal. The baseline scores 78.3% accuracy with 0.000 recall, which is why accuracy is not the headline metric |

## 15. Other important feature findings

| | |
|---|---|
| **Requirement** | Distributions, relationships |
| **Evidence** | Report §5.7 (eight findings); `outputs/figures/11_correlation_heatmap.png`; Notebook 01 §16 |
| **Verification** | Each finding recomputed in Notebook 06 §4 from the cleaned data |
| **Status** | **VERIFIED** |

---

## 16-23. The eight required visualisation types

All eight are present with real data, titles, axis labels, legends where there
is more than one series, and a written interpretation. Each file is asserted to
exist and to be over 10 KB by `verify_project.py`, and
`tests/test_dashboard_helpers.py` asserts every chart renders with a title and
both axis labels.

| # | Type | File | Subject | Status |
|---|---|---|---|---|
| 16 | **Area plot** | `outputs/figures/02_area_monthly_severity.png` | Monthly casualties by severity, 36 months | **VERIFIED** |
| 17 | **Histogram** | `outputs/figures/03_histogram_casualty_age.png` | Distribution of casualty age | **VERIFIED** |
| 18 | **Bar chart** | `outputs/figures/04_bar_ksi_rate_by_casualty_type.png` | KSI rate by road-user type, sorted | **VERIFIED** |
| 19 | **Pie chart** | `outputs/figures/05_pie_casualty_class.png` | Share by road-user class (3 slices) | **VERIFIED** |
| 20 | **Box plot** | `outputs/figures/06_box_age_by_class.png` | Age distribution by road-user class | **VERIFIED** |
| 21 | **Scatter plot** | `outputs/figures/07_scatter_district_volume_vs_ksi.png` | Local-authority volume vs KSI rate | **VERIFIED** |
| 22 | **Bubble plot** | `outputs/figures/08_bubble_hourly_ksi.png` | Hourly KSI rate, sized by volume | **VERIFIED** |
| 23 | **Line plot** | `outputs/figures/09_line_monthly_ksi_rate.png` | Monthly KSI rate, urban vs rural | **VERIFIED** |

**Audit note - are all eight genuinely meaningful here?** Yes, and the reasoning
is given with each chart rather than assumed:

- The **pie chart** is the only one that needed justifying. It is defensible
  because the three categories are mutually exclusive, exhaustive and few. With
  more categories a bar chart would have been used, and the notebook says so.
- The **scatter** and **bubble** charts required aggregating first: a scatter of
  389,132 individual casualties would plot two discrete codes and be unreadable.
  Aggregating to local authorities and to hour-of-day produces genuine
  continuous axes. The captions state this.

No chart was generated merely to tick a box, and no chart is misleading.

Interactive Plotly versions of all eight are on dashboard page **D**, and
`tests/test_dashboard_app.py` asserts that page renders.

---

## 24. Expected challenges

| | |
|---|---|
| **Requirement** | Discussed |
| **Evidence** | Report §6.1 (14 confirmed) and §6.2 (7 anticipated risks); slide 5; Notebook 02 |
| **Verification** | Every confirmed challenge has a row count computed from the data; the two lists are deliberately kept separate |
| **Status** | **VERIFIED** |
| **Notes** | The brief asked to distinguish confirmed issues from anticipated risks; §6.1 and §6.2 do exactly that |

## 25. Planned solutions

| | |
|---|---|
| **Requirement** | How each challenge will be addressed |
| **Evidence** | Report §7 (one row per challenge, with the reason); §7.1 preprocessing; §7.2 modelling; §7.3 QA |
| **Verification** | Each planned treatment is implemented in `src/road_safety/cleaning.py` and exercised by the test suite |
| **Status** | **VERIFIED** |

## 26. Word report

| | |
|---|---|
| **Requirement** | A .docx file that opens correctly |
| **Evidence** | `reports/phase1_report.docx` (687 KB) |
| **Verification** | Reopened with `python-docx`: 16 tables, 8 embedded images, all seven section headings found |
| **Status** | **VERIFIED** |

## 27. PDF report

| | |
|---|---|
| **Requirement** | A .pdf file that opens correctly |
| **Evidence** | `reports/phase1_report.pdf` (750 KB) |
| **Verification** | Reopened with `pypdf`: 19 pages, 44,478 characters of extractable text, all seven section titles found |
| **Status** | **VERIFIED** |
| **Notes** | Built with ReportLab from the same content, so neither Word nor LibreOffice is needed to produce it |

## 28. Minimum report length

| | |
|---|---|
| **Requirement** | At least 2-3 pages |
| **Evidence** | `reports/phase1_report.pdf` |
| **Verification** | `verify_project.py` counts PDF pages and fails below 3 |
| **Status** | **VERIFIED** |
| **Notes** | **19 pages.** The extra length is the column dictionary, the eight interpreted figures and the challenge tables, not filler |

## 29. Presentation with 6-8 slides

| | |
|---|---|
| **Requirement** | 6-8 slides |
| **Evidence** | `presentation/CET341_Project_Presentation.pptx` (226 KB) |
| **Verification** | Reopened with `python-pptx` and the slides counted; the build script fails if the count is not exactly 8. Slides were additionally exported to PNG and visually inspected for overflow |
| **Status** | **VERIFIED** |
| **Notes** | **Exactly 8 slides**, two per student |

## 30. Team members and project title on the presentation

| | |
|---|---|
| **Requirement** | Both present |
| **Evidence** | Slide 1 |
| **Verification** | Title verified present. Team names are **visible placeholders** |
| **Status** | **BLOCKED - action required by the team** |
| **Notes** | The four names were not supplied, and the brief says never to invent names. Slide 1 shows `[Student name]` x4 with a red instruction to replace them. `verify_project.py` reports this as a warning until they are filled in |

## 31. Problem statement and objective on the presentation

| | |
|---|---|
| **Evidence** | Slide 2 |
| **Verification** | `verify_project.py` extracts all slide text and asserts the required topics appear |
| **Status** | **VERIFIED** |

## 32. Dataset source and description on the presentation

| | |
|---|---|
| **Evidence** | Slide 1 (source table), slide 3 (structure, columns, leakage) |
| **Verification** | Slide text extracted and checked for "STATS19" and the dataset topic |
| **Status** | **VERIFIED** |

## 33. Initial EDA on the presentation

| | |
|---|---|
| **Evidence** | Slide 4 - two embedded real figures plus six findings |
| **Verification** | Slide text checked for "findings"; the figures are the same PNGs as in the report |
| **Status** | **VERIFIED** |

## 34. Expected challenges on the presentation

| | |
|---|---|
| **Evidence** | Slide 5 - 12 problems with measured counts, plus the under-16 investigation and anticipated risks |
| **Verification** | Slide text checked for "Confirmed" |
| **Status** | **VERIFIED** |

## 35. Planned next steps on the presentation

| | |
|---|---|
| **Evidence** | Slide 6 (cleaning plan), slide 8 (Phase 2 next steps) |
| **Verification** | Slide text extracted and checked |
| **Status** | **VERIFIED** |

## 36. Speaker notes

| | |
|---|---|
| **Requirement** | Not in the original brief; added for the four-student split |
| **Evidence** | `presentation/speaker_notes.md` (23,715 characters) |
| **Verification** | Contains a word-for-word script, key concepts, likely instructor questions with answers, and a suggested time for each of the eight slides |
| **Status** | **VERIFIED** |

---

## 37. Dashboard

| | |
|---|---|
| **Requirement** | Extension beyond the brief |
| **Evidence** | `dashboard/app.py`; `dashboard/README.md` |
| **Verification** | Launched with `streamlit run dashboard/app.py`; served HTTP 200 on `/_stcore/health`. **All seven pages exercised programmatically** with `streamlit.testing.v1.AppTest` in `tests/test_dashboard_app.py` - 15 tests, all passing |
| **Status** | **VERIFIED** |
| **Notes** | Pages tested individually for rendering; empty-filter and single-year selections tested for graceful handling |

## 38. Model integration in the dashboard

| | |
|---|---|
| **Requirement** | A genuine prediction from the saved model |
| **Evidence** | Dashboard page G; `models/ksi_pipeline.joblib` |
| **Verification** | `test_submitting_the_form_produces_a_real_prediction` fills the form, clicks submit, and asserts a prediction is displayed. `verify_project.py` separately loads the model and asserts a high-risk input scores higher than a low-risk one |
| **Status** | **VERIFIED** |
| **Notes** | Nothing is simulated. The model is loaded once per session via `cache_resource`, never retrained. Probabilities come from `predict_proba` and are shown only when the estimator provides them |

## 39. Machine learning model

| | |
|---|---|
| **Requirement** | A real predictive model where the data supports one |
| **Evidence** | `docs/MODEL_CARD.md`; `outputs/metrics/model_metrics.json`; Notebook 05 |
| **Verification** | Four candidates fitted and compared; selected on validation ROC-AUC; threshold tuned on validation; test split evaluated once |
| **Status** | **VERIFIED** |
| **Notes** | Test ROC-AUC **0.743** vs 0.500 baseline; recall on KSI **0.689** vs 0.000; balanced accuracy **0.675** vs 0.500 |

## 40. Notebook execution

| | |
|---|---|
| **Requirement** | Notebooks run from beginning to end in a fresh kernel |
| **Evidence** | `notebooks/01` through `notebooks/06` |
| **Verification** | `scripts/build_notebooks.py --execute` runs each in a **fresh kernel** via `nbconvert.ExecutePreprocessor` and writes the real outputs back. Any cell error fails the build |
| **Status** | **VERIFIED** |
| **Notes** | All six executed successfully. No output was typed in by hand |

## 41. Tests

| | |
|---|---|
| **Requirement** | Meaningful automated tests |
| **Evidence** | `tests/` - 7 files |
| **Verification** | `pytest -q` run; `verify_project.py` runs the suite again and fails on a non-zero exit code |
| **Status** | **VERIFIED** |
| **Notes** | 230 tests. Includes regression tests for both data traps and an assertion that the preprocessor's learned mean matches the training split, not the full dataset |

## 42. README and reproducibility

| | |
|---|---|
| **Requirement** | Setup, execution, troubleshooting |
| **Evidence** | `README.md` (17,895 characters); `docs/REPRODUCIBILITY.md` |
| **Verification** | The documented commands are the ones actually used to build this project. Windows PowerShell syntax throughout |
| **Status** | **VERIFIED** |
| **Notes** | `REPRODUCIBILITY.md` lists the expected figures so a later run can be checked against them |

## 43. Git status

| | |
|---|---|
| **Requirement** | Repository initialised, nothing inappropriate tracked |
| **Evidence** | `.gitignore`; `git log` |
| **Verification** | `verify_project.py` lists tracked files and asserts no raw CSV, no `.venv`, and no `.env` is tracked |
| **Status** | **VERIFIED** |
| **Notes** | See "Remaining actions" below for publication status |

---

## Additional requirements met

| Requirement | Evidence | Status |
|---|---|---|
| At least three datasets researched | `docs/DATASET_SELECTION.md` - all three downloaded and measured | **VERIFIED** |
| Weighted candidate comparison | `DATASET_SELECTION.md` §3, with the arithmetic shown | **VERIFIED** |
| Raw data preserved unmodified | SHA-256 per file in `MANIFEST.json`; re-hashed by `verify_project.py`; a test hashes before and after loading | **VERIFIED** |
| Data acquisition is reproducible | `scripts/download_data.py`, no credentials needed | **VERIFIED** |
| Dataset manifest with provenance | `data/raw/MANIFEST.json` | **VERIFIED** |
| Raw / interim / processed kept separate | `data/README.md` | **VERIFIED** |
| Cleaning log of every transformation | `outputs/tables/cleaning_log.csv`, 57 entries; a test asserts every entry has a justification | **VERIFIED** |
| Cleaned data reloaded and verified | Notebook 03 §13 reloads the Parquet and compares shape and dtypes | **VERIFIED** |
| Before/after quality comparison | `outputs/tables/quality_before_after.csv`; Report §5.4 | **VERIFIED** |
| Leakage prevention | Excluded by name **and asserted** in code | **VERIFIED** |
| Fit on training data only | Verified by comparing the scaler's learned mean against the training and full-dataset means | **VERIFIED** |
| Model card | `docs/MODEL_CARD.md` | **VERIFIED** |
| Model artefact loads and predicts | `verify_project.py` makes two real predictions and checks they are ordered sensibly | **VERIFIED** |
| No untrusted model loading | `load_pipeline()` defaults to the configured path, never user input; documented in `models/README.md` | **VERIFIED** |
| Modular, reused code | Notebooks, dashboard, scripts and tests all import `src/road_safety/` | **VERIFIED** |
| Relative paths only | Root found by walking up to `config/config.yaml`; no absolute path in any source file | **VERIFIED** |
| Reproducible random seed | One seed in `config/config.yaml`, used everywhere | **VERIFIED** |
| Secrets excluded | `.gitignore`; `.env.example` holds no real values | **VERIFIED** |

---

## Remaining actions before submission

| # | Action | Who | Why |
|---|---|---|---|
| 1 | **Replace the four `[Student name]` placeholders on slide 1** | The team | Names were not supplied, and inventing them is not acceptable. `verify_project.py` warns until this is done |
| 2 | Add the team members' names to the report title page if the instructor requires them there | The team | Same reason |
| 3 | Rehearse the presentation against `speaker_notes.md` | The team | Target is 12-14 minutes |
| 4 | Confirm the instructor's preferred submission format | The team | Both .docx and .pdf are provided |

---

## Items not verified, and why

| Item | Status | Reason |
|---|---|---|
| Team member names | **BLOCKED** | Not supplied; deliberately left as visible placeholders rather than invented |
| Visual screenshot of the running dashboard | **NOT VERIFIED** | No browser-automation tooling was available in this environment. The dashboard was instead verified functionally: it served HTTP 200, and all seven pages plus the prediction form were exercised by 15 passing `AppTest` tests |
| Instructor's exact marking rubric | **NOT VERIFIED** | Not supplied. This checklist is built from the assignment brief as given |
| Long-term stability of the DfT download URLs | **NOT VERIFIED** | Outside our control. The manifest records checksums so a future change is detectable, and `README.md` documents the manual fallback |

---

*Generated from the assignment brief. Re-check everything with
`python scripts\verify_project.py`.*
