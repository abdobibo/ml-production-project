# Breast Cancer Classifier — From Notebook to Production Python

## Project goal

This project takes a small machine-learning experiment and turns it into a clean,
reproducible Python application. The model itself is deliberately simple; the point is the
engineering around it: a clear package layout, configuration through environment variables,
logging instead of `print`, explicit error handling, a leakage-free preprocessing pipeline,
and a saved model that can be reloaded and used for prediction without retraining.

Work happened in two stages:

1. **Exploration** — `notebooks/01_exploration.ipynb` inspects the data, runs every ML step
   by hand, and checks with assertions that the results make sense (class ratio preserved by
   the split, scaler fitted on training data only, model beats the majority-class baseline,
   save/reload reproduces predictions).
2. **Engineering** — the validated logic was moved into the `production_app` package, one
   responsibility per module. The package is the source of truth; it does not import or
   depend on the notebook.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html),
bundled with scikit-learn, so no download or credentials are needed.

| Property | Value |
|---|---|
| Rows | 569 |
| Features | 30 numeric measurements of cell nuclei (radius, texture, area, …) |
| Missing values | none |
| Classes | `0 = malignant` (212, 37.3%), `1 = benign` (357, 62.7%) |

The classes are moderately imbalanced, so the train/test split is stratified. Feature
ranges differ by several orders of magnitude (from ~0.001 to ~4,000), so the features are
standardised.

## ML pipeline

```
load → inspect → split (stratified) → preprocess + fit → evaluate → save → reload → predict
```

The preprocessing (`StandardScaler` inside a `ColumnTransformer`) and the model are combined
in a single scikit-learn `Pipeline`. Calling `fit` on the training split is the only time
the scaler learns its means and standard deviations, so the test set never influences
training (**no data leakage**). The whole fitted pipeline is saved with joblib, so prediction
applies exactly the same transformation that was used in training.

The saved file is a small bundle (`ModelArtifact`) holding the fitted pipeline, the
feature names and class names it was trained with, and the scikit-learn version. Feature
names are used to validate prediction input; the version is checked on load and a warning
is logged if it differs.

## Model choice

**Logistic Regression** with default regularisation and `max_iter=1000`. It is a strong
baseline for this dataset, fast, deterministic with a fixed seed, and easy to explain
(one weight per standardised feature). No hyperparameter tuning was done, because the
assignment grades engineering quality, not accuracy.

## Evaluation results

Held-out test set: 114 rows (20%, stratified, `RANDOM_STATE=42`). Precision, recall and F1
treat `benign` (label 1) as the positive class. These numbers come from
`python run.py train` and match the notebook exactly.

| Metric | Score |
|---|---|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1 | 0.9861 |

Confusion matrix (rows = true, columns = predicted):

| | pred malignant | pred benign |
|---|---|---|
| **true malignant** | 41 | 1 |
| **true benign** | 1 | 71 |

Per-class report:

```
              precision    recall  f1-score   support

   malignant     0.9762    0.9762    0.9762        42
      benign     0.9861    0.9861    0.9861        72

    accuracy                         0.9825       114
```

For context, always predicting the majority class would score 0.6316 accuracy, and the
model's train accuracy (0.9890) is close to its test accuracy, so there is no sign of
serious overfitting.

## Folder structure

```
ml-production-project/
├── notebooks/
│   └── 01_exploration.ipynb   # Stage A: experiments and validation evidence
├── production_app/
│   ├── __init__.py            # marks the package
│   ├── config.py              # settings from environment / .env, with validation
│   ├── logging_config.py      # one-time logging setup + get_logger()
│   ├── data.py                # load dataset, inspect, stratified split
│   ├── preprocessing.py       # builds the (unfitted) StandardScaler transformer
│   ├── training.py            # builds Pipeline(preprocessor, model) and fits it
│   ├── evaluation.py          # accuracy, precision, recall, F1, confusion matrix, report
│   ├── model_service.py       # save / load artifact, validate input, predict
│   └── main.py                # orchestrates the workflows
├── models/                    # saved pipeline is written here (not committed)
├── examples/
│   ├── sample_input.json      # 3 valid rows for a prediction demo
│   └── invalid_input.json     # a broken row, to see input validation in action
├── run.py                     # CLI: train | predict | all
├── .env.example               # all settings, with safe example values
├── .gitignore
├── .pre-commit-config.yaml    # whitespace/YAML/TOML checks + Ruff + Black
├── pyproject.toml             # dependencies + Ruff/Black configuration
├── uv.lock                    # exact, reproducible dependency versions
└── README.md
```

**Why `models/` is empty in Git.** The trained pipeline is a generated binary, so it is
ignored (`models/*` in `.gitignore`, with a `.gitkeep` to keep the folder). Training takes
under a second and is fully reproducible, so `python run.py train` recreates the identical
artifact on any machine.

## Setup and run guide

### 1. Prerequisites

- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs the right
  Python version by itself; the project uses Python 3.12, pinned in `.python-version`)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/ml-production-project.git
cd ml-production-project
uv sync
```

`uv sync` creates `.venv/` and installs the exact versions recorded in `uv.lock`
(runtime and dev tools). Every command below runs through `uv run`, which uses that
environment; there is no need to activate it manually. In VS Code, pick
`.venv/bin/python` (or `.venv\Scripts\python.exe` on Windows) as the interpreter.

### 3. Configure environment variables

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `development` | Environment label shown in logs |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `MODEL_PATH` | `models/breast_cancer_pipeline.joblib` | Where the pipeline is saved/loaded (relative paths are relative to the project root) |
| `TEST_SIZE` | `0.2` | Fraction of rows held out for testing |
| `RANDOM_STATE` | `42` | Seed for the split and the model |
| `MODEL_MAX_ITER` | `1000` | Maximum solver iterations for Logistic Regression |

The defaults in `config.py` match `.env.example`, so the project also runs without a
`.env`. Real environment variables override `.env` (e.g. `LOG_LEVEL=DEBUG uv run python run.py train`).
Invalid values stop the program with a clear message, e.g. `TEST_SIZE must be between 0 and 1`.

### 4. Train the model

```bash
uv run python run.py train
```

This loads and inspects the data, splits it, fits the pipeline, logs all metrics, and saves
the pipeline to `MODEL_PATH`. Logs go to stderr; a JSON summary of the metrics is printed
on stdout.

### 5. Predict with the saved model

```bash
uv run python run.py predict                                   # uses examples/sample_input.json
uv run python run.py predict --input path/to/your_input.json
```

Prediction only loads the saved pipeline — it never retrains. The input file is a JSON
object (one row) or a list of objects, keyed by the 30 feature names (see
`examples/sample_input.json`). Output:

```json
[
  {
    "label": 0,
    "class_name": "malignant",
    "probabilities": { "malignant": 1.0, "benign": 0.0 }
  },
  ...
]
```

### 6. Full workflow with the reload check

```bash
uv run python run.py all
```

Runs train → save → reload, confirms that the reloaded pipeline reproduces all 114 test
predictions (probabilities compared exactly), then predicts on the sample input. The log
line to look for is:

```
Reload check passed: 114 test predictions identical after save/load
```

### 7. Error handling you can try

```bash
uv run python run.py predict --input examples/invalid_input.json   # missing feature -> clear error, exit 1
rm models/breast_cancer_pipeline.joblib && uv run python run.py predict  # no model -> "run train first", exit 1
TEST_SIZE=1.5 uv run python run.py train                           # bad config -> exit 2
```

Expected problems (no model yet, malformed input, bad configuration) are caught and logged
with a clear message and a non-zero exit code. Anything unexpected is logged with its full
traceback and re-raised, never silently swallowed.

### 8. Code quality

```bash
uv run pre-commit install           # run hooks automatically on every commit
uv run pre-commit run --all-files   # run them now
uv run ruff check .                 # lint only
uv run black --check .              # formatting only
```

Ruff enforces pycodestyle, pyflakes, import order, bugbear, type annotations on every
function (`ANN`), and bans `print` in application code (`T20`). The Ruff and Black hooks
run from the project environment, so they use the same versions as `uv.lock`.

### 9. Re-run the notebook (optional)

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
```

Or open it in VS Code and select the `.venv` kernel. The notebook writes its save/reload
test to a temporary folder, so it never touches `models/`.
