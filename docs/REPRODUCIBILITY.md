# Reproducibility

What has to be true for someone else to get the same numbers, and how this
project makes each of them true.

---

## 1. The exact commands

From a clean checkout on Windows:

```powershell
cd "D:\Project Data Cleansing"

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe scripts\download_data.py          # ~1 min,  152 MB
.\.venv\Scripts\python.exe scripts\run_pipeline.py           # ~9 min
.\.venv\Scripts\python.exe scripts\build_docs.py             # ~30 s
.\.venv\Scripts\python.exe scripts\build_report.py           # ~30 s
.\.venv\Scripts\python.exe scripts\build_presentation.py     # ~10 s
.\.venv\Scripts\python.exe -m pytest -q                      # ~40 s
.\.venv\Scripts\python.exe scripts\verify_project.py         # ~2 min
```

On macOS or Linux the only change is `python3.12 -m venv .venv` and
`./.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

---

## 2. Environment

**Python 3.12**, pinned deliberately. The project was developed on 3.12.10. It
is not pinned to 3.13 or 3.14 because the scientific stack's wheel availability
is less settled there, and a dependency that has to build from source is a
reproducibility problem on Windows.

Every dependency in `requirements.txt` is pinned to an **exact** version (`==`,
never `>=`). An unpinned `scikit-learn` would eventually change a default and
silently alter the model.

The exact versions used to produce the committed results are recorded inside
`models/ksi_pipeline_metadata.json`, so you can tell whether a difference in
results comes from your environment or from a change in the code.

---

## 3. The data

### It is public and needs no credentials

The DfT publishes the files over plain HTTPS under the Open Government Licence
v3.0. There is no Kaggle account, API key or token anywhere in this project.

### Provenance is recorded

`scripts/download_data.py` writes `data/raw/MANIFEST.json` containing, per file:
the source URL, the retrieval timestamp, the byte size, a **SHA-256 checksum**,
and the verified row and column counts.

`MANIFEST.json` is committed even though the CSVs are not, so provenance
survives without the bytes.

### The raw files are never modified

Every function in `src/road_safety/` takes a DataFrame and returns a new one.
No code path opens anything under `data/raw` for writing.

This is checked, not merely asserted:

- `tests/test_data_loading.py::TestRawDataIsNeverModified` hashes the raw files,
  runs the loader, and hashes them again.
- `scripts/verify_project.py` re-hashes every raw file against the manifest and
  fails if one byte differs.

### A caveat about re-downloading

The DfT **revises** published years - severity adjustments and late-reported
collisions are incorporated in later releases. If you download months from now
and the checksums no longer match the manifest, that is a legitimate upstream
revision, not corruption. Re-run the pipeline; the figures will shift slightly.
The manifest is what lets you tell the two cases apart.

---

## 4. Determinism

| Source of randomness | How it is controlled |
|---|---|
| Train/validation/test split | `random_state = seed()` from `config/config.yaml` (42) |
| Random Forest | `random_state` passed explicitly |
| HistGradientBoosting | `random_state` passed explicitly |
| Permutation importance | `random_state` passed; subsample drawn with the same seed |
| `df.sample()` in notebooks | `random_state` passed explicitly |

`config/config.yaml` holds a single `random_seed`, read through
`road_safety.config.seed()`. There is one seed in the project, not one per file.

**Measured result on this machine.** Notebook 05 retrained the model from
scratch in a separate kernel, independently of `scripts/run_pipeline.py`. The
resulting `models/ksi_pipeline.joblib` was **byte-identical** to the one the
pipeline had produced - `git diff` reported no change at all. Only the
`created_utc` timestamp in the metadata sidecar differed. So on a fixed machine
the training is exactly reproducible, not merely approximately so.

**What is still not guaranteed bit-identical across machines.**
Floating-point reductions in BLAS can differ by CPU architecture and thread
count, so the fourth decimal place of a metric may vary between machines. Model
*selection* and every conclusion in the report are unaffected. Set
`LOKY_MAX_CPU_COUNT` to a fixed value to reduce even that variation.

---

## 5. Paths

No absolute path appears in any source file. `road_safety.config` walks up the
directory tree until it finds `config/config.yaml`, and everything else is
resolved relative to that root.

This is why the same code works when run from the project root (`pytest`,
`scripts/`), from inside `notebooks/` (Jupyter sets the CWD to the notebook
folder), and from `dashboard/`.

Moving the project to another drive or folder requires no edits.

---

## 6. One implementation of each step

The notebooks, the dashboard, the scripts and the tests all import from
`src/road_safety/`. There is no second copy of the cleaning logic anywhere.

The practical consequence: the dashboard **cannot** display a number that
disagrees with the report, because it does not compute any numbers of its own -
it calls the same aggregation functions.

---

## 7. Every transformation is recorded

`outputs/tables/cleaning_log.csv` has one row per change, with the problem, the
action, the number of rows and cells affected, and a written justification. 57
entries, 0 rows silently dropped.

A test asserts that **every** entry has a justification longer than 20
characters, so an undocumented transformation fails the suite.

---

## 8. No leakage, enforced in code

Severity-derived columns are listed in `config/config.yaml` and excluded by
name. The exclusion is then **asserted** by
`data_validation.validate_no_leakage`, which also catches derived names such as
a one-hot column `collision_severity_2`.

A convention can be forgotten; an assertion fails the build. `build_feature_spec`
raises if a leaking column ever reaches the feature list.

---

## 9. Fit on training data only

Imputation, scaling and encoding all **learn** parameters from data. They live
inside a single `sklearn.Pipeline`, and `fit` is called exactly once, on the
training split. Validation and test data only ever reach `predict` and
`predict_proba`.

This is verified rather than assumed:
`tests/test_model.py::test_the_fitted_preprocessor_was_fitted_only_on_training_rows`
compares the scaler's learned mean against the training-split mean and against
the full-dataset mean, and asserts it matches the first and not the second.

---

## 10. The test set is used once

The validation split chooses between candidate models and tunes the decision
threshold. The test split is evaluated once, at the very end, in Stage 8 of the
pipeline. No tuning decision touches it.

---

## 11. Verifying someone else's run

```powershell
python scripts\verify_project.py
```

It checks that files exist **and that they work**: it opens the Word document
and counts its sections, extracts text from the PDF, counts the slides in the
PowerPoint, loads the model and makes two real predictions (asserting that a
higher-risk input scores higher), re-hashes the raw data, runs the full test
suite, and inspects what Git is tracking.

Exit code 0 means everything passed.

---

## 12. Expected figures

If your run reproduces correctly, you should see these. Small differences in
the last decimal are acceptable (see section 4); large differences are not.

| Figure | Expected |
|---|---|
| Casualty rows | 389,132 |
| Distinct collisions | 306,710 |
| Merged columns | 59 raw, 93 cleaned |
| Hidden sentinel cells in the raw merge | 1,233,605 |
| Blank cells in the raw merge | 30 |
| Cleaning log entries | 57 |
| Rows removed by cleaning | 0 |
| Sentinel cells after cleaning | 0 |
| KSI positives | 84,592 (21.74%) |
| Test ROC-AUC | 0.743 |
| Test recall on KSI | 0.689 |
| Tests passing | 215 |

---

## 13. Known environment quirks

**`UserWarning: Could not find the number of physical cores`** - a harmless
joblib warning on Windows. Silence it with `$env:LOKY_MAX_CPU_COUNT = "4"`.

**`OptimizeWarning: Unknown solver options: iprint`** - emitted by
scikit-learn 1.5.2 with `LogisticRegression(n_jobs=-1)`. It does not affect the
fit.

**Pandas mixed-type warnings on read** - already handled: the loader passes
`low_memory=False` and reads identifier columns as strings.

**Memory** - the merged dataset is about 282 MB in RAM. 8 GB is comfortable; the
pipeline peaks near 2 GB during model fitting.
