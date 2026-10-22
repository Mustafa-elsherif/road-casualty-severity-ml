# Models

| File | What it is |
|---|---|
| `ksi_pipeline.joblib` | The fitted scikit-learn `Pipeline`: preprocessing **and** estimator in one object |
| `ksi_pipeline_metadata.json` | The feature list, metrics, environment versions and creation date |

## Why the preprocessing is inside the artefact

The saved object contains the fitted imputers, the scaler and the one-hot
encoder, not just the trained estimator. So the dashboard loads one thing that
already knows how to transform an input row, and **there is no way for it to
preprocess differently from how the training data was preprocessed** - it does
not hold its own copy of that logic.

It also means every learned quantity in the file - each imputer's fill value,
the scaler's mean and standard deviation, the encoder's category lists - was
estimated from the training split alone, because `fit` was called exactly once,
on that split.

## Using it

```python
import sys; sys.path.insert(0, "src")
from road_safety import modeling

pipeline = modeling.load_pipeline()
features = modeling.load_metadata()["features"]

row = modeling.build_input_frame({"age_of_casualty": 72, "speed_limit": 60}, features)
prediction = modeling.predict_one(pipeline, row)
print(prediction.label, prediction.probability_ksi)
```

Any feature you omit becomes `NaN` and is filled by the fitted imputer, so a
handful of inputs is enough for a model that consumes 72.

> The decision threshold is **not 0.5**. It was tuned on the validation split and
> is recorded in `outputs/metrics/model_metrics.json`.

## Regenerating

```powershell
python scripts/run_pipeline.py
```

With the seed fixed in `config/config.yaml`, the splits and the fitted model are
reproducible.

## Security

`joblib.load` executes pickled code. `modeling.load_pipeline()` defaults to the
path in `config/config.yaml` rather than accepting a user-supplied location, and
only artefacts this project produced should ever be placed there. **Never point
it at a `.joblib` file from an untrusted source.**

## Full details

See `docs/MODEL_CARD.md` for the task definition, training data, splitting
strategy, metrics against the baseline, feature importance, expected input
schema and limitations.
