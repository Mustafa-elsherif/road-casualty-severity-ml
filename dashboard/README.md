# Dashboard

```powershell
streamlit run dashboard/app.py
```

Then open <http://localhost:8501>. Launch it from the **project root**, not from
inside this folder.

## Prerequisites

The dashboard reads what the pipeline produces, so run these first:

```powershell
python scripts/download_data.py
python scripts/run_pipeline.py
```

If they have not been run, the dashboard says so and gives you the command,
rather than failing with a traceback.

## Pages

| Page | What it does |
|---|---|
| **A. Project overview** | Problem, objective, KPI cards, before/after scorecard, headline findings |
| **B. Dataset explorer** | Record preview, column selection, search, the official code list per column, descriptive statistics, CSV export |
| **C. Data quality analysis** | Blank vs hidden missingness, duplicates, type issues, outliers, and dataset-specific defects with a verdict for each - switchable between raw and cleaned |
| **D. Interactive EDA** | All eight required chart types as interactive Plotly figures, driven by the sidebar filters, each with an interpretation |
| **E. Before / after cleaning** | Measured scorecard, the full cleaning log, and an explanation of why blank cells increase |
| **F. Processing & export** | A sandbox for trying cleaning options on a copy, with export. **Never writes to `data/raw`.** |
| **G. Severity prediction** | A form that feeds the **real saved pipeline**, plus batch scoring from an uploaded CSV |

## It has no arithmetic of its own

Every number comes from `road_safety.data_quality` and
`road_safety.visualization` - the same functions the notebooks and the report
use. The dashboard cannot display a figure that disagrees with the report,
because it does not compute any.

## The prediction page is real

- The fitted pipeline is loaded once per session with `st.cache_resource`, so it
  is never retrained, and never re-unpickled on a rerun.
- Your inputs are assembled into the exact schema the model was trained on,
  using the feature list from the metadata sidecar - so the form cannot drift
  out of step with the model.
- Anything left as *Not known* becomes `NaN` and is filled by the imputer that
  was fitted on the training data.
- Probabilities come from `predict_proba`, and are shown only when the estimator
  actually provides them.
- The class is decided against the **tuned threshold**, not 0.5.

Nothing is simulated, and no confidence figure is invented.

## Design rules applied

- A fixed categorical hue order, assigned by slot and never cycled.
- One y-axis per chart; no dual-axis charts anywhere.
- Scatter and bubble charts cap at three series, because those forms put every
  pair of colours on screen simultaneously.
- Severity uses reserved status colours rather than arbitrary series hues.
- An empty filter selection produces a helpful empty state, not a crash.

## Troubleshooting

**"The cleaned dataset is not available yet"** - run `scripts/run_pipeline.py`.

**"No trained model is available"** - run `scripts/run_pipeline.py` (the full
run, not `--skip-model`).

**`streamlit: command not found`** - use the venv copy:
`.\.venv\Scripts\streamlit.exe run dashboard\app.py`.

**Slow first load** - the cleaned dataset is 389,132 rows. It is cached after
the first read; subsequent interactions are fast.
