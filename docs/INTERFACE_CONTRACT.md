# EcoVision — Interface Contract (A0 Foundation, R1-corrected)

This document defines the **shared contract** that A1/A2/A3 implementation sessions must satisfy
and that the A4 Streamlit integration will rely on.

**Status:** Foundation contract (A0, corrected in A0-CP01-R1). It defines shapes and obligations.
It does **not** claim that trained artifacts exist yet.

## 1. Global Rules

- `random_state=42` wherever applicable (splits, models, CV, sampling, any stochastic step).
- Fit all learned preprocessing (imputers, scalers, encoders, vectorizers, feature selectors, etc.)
  on **training data only**. Persist the fitted preprocessing inside the saved model pipeline/artifact.
- Never select models or tune hyperparameters using the held-out test set.
- The test set is touched only for final evaluation after model selection is complete.
- Each project owns its namespace; do not cross-import project-private training code.
- No fake confidence scores, no fabricated probabilities, no fabricated metrics or notebook outputs.

## 2. Directory / Namespace Ownership

| Concern | A1 (Regression) | A2 (Classification) | A3 (Images) |
|---|---|---|---|
| Data workspace | `data/air_quality/` | `data/forest_cover/` | `data/plant_disease/` |
| Source code | `src/regression/` | `src/classification/` | `src/images/` |
| Model artifacts | `models/regression/` | `models/classification/` | `models/images/` |
| Results | `results/regression/` | `results/classification/` | `results/images/` |
| Tests | `tests/regression/` | `tests/classification/` | `tests/images/` |
| Notebook | `notebooks/01_air_pollution_regression.ipynb` | `notebooks/02_forest_cover_classification.ipynb` | `notebooks/03_plant_disease_classification.ipynb` |

## 3. Required Artifact Contract (Per Project)

Each project must produce the following (paths relative to repo root):

| Artifact | Required path | Purpose |
|---|---|---|
| Best model artifact | `models/<project>/best_model.joblib` | Serialized inference-ready model (prefer a sklearn Pipeline including preprocessing) |
| Model metadata | `models/<project>/metadata.json` | Machine-readable model/card metadata (see schema below) |
| Model comparison | `results/<project>/model_comparison.csv` | Per-model metric comparison table |
| Data quality report | `results/<project>/data_quality.json` | Before/after data quality summary (machine-readable) |
| Split summary | `results/<project>/split_summary.json` | Train/validation/test counts and split strategy |
| Handoff report | `results/<project>/handoff.md` | Evidence-based handoff (commands, metrics, blockers) |

`<project>` is one of: `regression`, `classification`, `images`.

### 3.1 `metadata.json` (minimum schema)

```json
{
  "project": "regression | classification | images",
  "task_type": "regression | multiclass_classification | image_classification",
  "model_name": "<human-readable model name>",
  "model_library": "scikit-learn",
  "model_class": "<e.g. sklearn.ensemble.RandomForestRegressor>",
  "artifact_path": "models/<project>/best_model.joblib",
  "training_notebook": "notebooks/<...>.ipynb",
  "random_state": 42,
  "target": "<target column or label name>",
  "feature_names": ["..."],
  "class_names": ["..."],
  "class_label_map": {"<model_class_id>": "<human-readable label>", "...": "..."},
  "input_schema": { "...": "project-specific schema (see section 4)" },
  "output_schema": { "...": "project-specific schema (see section 4)" },
  "metrics": { "...": "final validation/test metrics" },
  "trained_at": "<ISO-8601 timestamp>",
  "training_source_revision": "<git commit SHA of the source used for training>",
  "artifact_publication_revision": "<git commit SHA that published the artifact, if different/known>",
  "dataset_manifest": "<path to checksum/provenance manifest>",
  "notes": "Any important caveats"
}
```

Rules:
- `project`, `task_type`, `model_name`, `target`, `input_schema`, and `output_schema` are required.
- `feature_names` is required for tabular projects (A1/A2): non-empty list of unique, non-empty strings in the exact model input order.
- `class_names` and/or `class_label_map` is required for classification projects (A2/A3).
- **Class mapping (A2/A3):** `model.classes_` is the authoritative ordering of classifier probability columns. If human-readable labels differ from model class identifiers, metadata must provide an explicit `class_label_map` keyed by class ID. `class_names` may be used only when it is identical to `model.classes_` values/order; a same-length list with different values/order is ambiguous and must be rejected. Mappings must be complete, non-duplicate, and compatible.
- `metrics` must contain the final reported metrics (validation + held-out test, clearly labeled).
- `training_source_revision` records the source revision used for training. Do **not** require an impossible self-reference to the commit whose own hash would contain the generated artifact; if training and publication happen in different commits, record the training source revision and the artifact publication revision separately.
- All fields must reflect actual training/evaluation evidence. No placeholder metrics.

### 3.2 `data_quality.json` (minimum schema)

Must be machine-readable and include at least:
- `project`, `dataset_name`, `source_url`
- `record_count_before`, `record_count_after`
- `missing_values_before`, `missing_values_after` (summary)
- `duplicate_count_before`, `duplicate_count_after` (where applicable)
- `steps` (ordered list of cleaning/preprocessing actions taken)
- `notes`

### 3.3 `split_summary.json` (minimum schema)

Must include at least:
- `project`, `strategy` (e.g., train/val/test, stratified, time-based — justified by project)
- `random_state` (42 where applicable)
- `train_count`, `validation_count`, `test_count`
- `total_count`
- `target_distribution` (or class distribution) per split where applicable

### 3.4 `model_comparison.csv` (minimum columns)

Must contain one row per evaluated algorithm and include at least:
- `model_name`
- the project-appropriate evaluation metrics (see section 5)
- `is_best` (boolean or equivalent marker)

The CSV must reflect **actual** executed evaluation results.

## 4. Inference Module Contract

### 4.1 Required entry points

- `src/regression/inference.py`
- `src/classification/inference.py`
- `src/images/inference.py`

Each module must expose:

```python
def predict(input_data):
    """Run inference using the project's saved best-model artifact.

    See project-specific schema below.
    """
```

### 4.2 Common behavior

- `predict` must be importable without side effects (no training, no downloads, no UI).
- If the required model artifact is missing, `predict` must raise a clear `FileNotFoundError`
  with an actionable message pointing to the expected artifact path.
- If required metadata is missing, `predict` must raise a clear `FileNotFoundError`.
- Malformed metadata JSON must fail clearly (`ValueError`).
- Missing required metadata fields must not silently trigger unsafe defaults. Inference modules
  must validate project identity and required inference schema fields before invoking a saved model.
- `predict` must validate input shape/types and raise `ValueError` / `TypeError` with a clear
  message on invalid input.
- `predict` must load the artifact and required metadata from the project contract paths by
  default, but must allow optional `model_path` and `metadata_path` overrides (keyword-only)
  so tests can use fixtures.
- The implementation must be deterministic for a fixed artifact and fixed input.
- No fabricated confidence/probability values.

### 4.3 A1 — Regression (`src/regression/inference.py`)

**Task:** one-hour-ahead PM2.5 prediction.

**Input (`input_data`):** one of
- `dict[str, Any]` — a single record
- `list[dict[str, Any]]` — a batch of records
- `pandas.DataFrame` — a batch of records

**Raw input vs engineered features:**
- Raw inference inputs may contain current observations and the required historical context needed
  to compute lag/rolling/time features (as documented by A1 in `metadata.json.input_schema`).
- `metadata.json.feature_names` is the exact, ordered list of engineered model features expected
  by the saved model/pipeline. The inference module must validate required `feature_names` and
  order; it must not silently invent feature names.
- Exact timestamp alignment and the one-hour-ahead target definition must be documented by A1.
- No future-derived features are permitted.

**Output:** a dict with at least
```json
{
  "project": "regression",
  "model_name": "<string>",
  "predictions": [<number>, ...],
  "n": <int>
}
```
- For a single-record input, `predictions` contains one value and `n == 1`.
- Values are numeric (Python float / JSON number).

### 4.4 A2 — Structured Classification (`src/classification/inference.py`)

**Task:** predict forest cover class (Covertype).

**Input (`input_data`):** same container shapes as A1 (dict / list[dict] / DataFrame).

**Schema / mapping rules:**
- Required keys/columns are the feature set declared in `metadata.json.feature_names` (exact order).
- `metadata.json.feature_names` is the exact model input schema after any required encoding.
- User-facing inputs may be converted into validated one-hot/encoded features by the A2
  preprocessing/inference implementation, but that conversion must be explicit and documented.
- Forest cover class identifiers and readable label mapping must be documented.
- `model.classes_` is the authoritative ordering of classifier probability columns.
- If readable names differ from model class identifiers, provide explicit `class_label_map`.
- Do not assume `class_names` ordering matches `model.classes_` merely because lengths match.

**Output:** a dict with at least
```json
{
  "project": "classification",
  "model_name": "<string>",
  "predictions": ["<class_label>", ...],
  "n": <int>
}
```
Optional when the model genuinely supports `predict_proba`:
- `probabilities`: list of per-class probability mappings keyed by resolved class label, in
  `model.classes_` order. Probabilities must be validated (finite, [0,1], rows sum to ~1, aligned
  to `model.classes_`). Never fabricate probabilities.

### 4.5 A3 — Image Classification (`src/images/inference.py`)

**Task:** predict plant disease class from a leaf image.

**Input (`input_data`):** one of
- `str` or `pathlib.Path` — path to an image file
- `bytes` — raw image bytes
- `PIL.Image.Image` — an in-memory PIL image
- `numpy.ndarray` — image array (HWC or equivalent; document the accepted layout)

Batch input (optional extension): a list of the above. The A3 implementation must document which
forms are accepted.

**Preprocessing / schema rules:**
- Image preprocessing must exactly match the final training implementation.
- `metadata.json.input_schema` must explicitly declare preprocessing configuration (minimum:
  `image_size` and `feature_extraction` mode/parameters). The inference module must not silently
  invent image preprocessing parameters.
- No default flattened-RGB fallback when the accepted model requires HOG/color/texture features.
  If the metadata declares an unsupported feature extraction mode, inference must fail clearly.
- `model.classes_` is the authoritative ordering of classifier probability columns.
- If readable names differ from model class identifiers, provide explicit `class_label_map`.

**Output:** a dict with at least
```json
{
  "project": "images",
  "model_name": "<string>",
  "predictions": [
    {
      "label": "<class_name>",
      "confidence": <number between 0 and 1 or null>
    }
  ],
  "n": <int>
}
```

Confidence rules (mandatory):
- `confidence` is a **nullable** field and must always be present.
- If the model exposes a genuine `predict_proba()` output, `confidence` is the predicted class
  probability from that validated probability vector (aligned via `model.classes_`).
- If `predict_proba()` is unavailable (e.g. decision_function-only or predict-only models),
  `confidence` must be `null`. Do **not** convert decision_function scores into probabilities.
- Never use `1.0` as a placeholder confidence.
- Do not expose top-k probabilities when `predict_proba` is unavailable.

### 4.6 Error contract

| Condition | Expected error |
|---|---|
| Missing artifact | `FileNotFoundError` with actionable message |
| Missing metadata | `FileNotFoundError` with actionable message |
| Malformed metadata JSON / invalid metadata schema | `ValueError` |
| Metadata project/schema mismatch | `ValueError` |
| Malformed / missing required input fields | `ValueError` |
| Wrong input type | `TypeError` |
| Corrupt/unreadable image (A3) | `ValueError` (with cause preserved where useful) |
| Invalid/misaligned probability output | `ValueError` |

## 5. Evaluation Contract (Minimum)

All evaluation must be based on actual executed runs. The held-out test set is used only once for
final reporting after selection/tuning is complete.

### A1 — Regression (6 models required)

Report at least: `MAE`, `RMSE`, `R2` (and optionally `MAPE` where meaningful).
Include per-model comparison and the selected best model rationale.

### A2 — Structured Multiclass Classification (6 models required)

Report at least: `accuracy`, `macro_f1`, `weighted_f1` (and optionally precision/recall/confusion matrix).
Include per-model comparison and the selected best model rationale.

### A3 — Image Classification (3 models required)

Report at least: `accuracy`, `macro_f1`, `weighted_f1` (and optionally top-k accuracy/confusion matrix).
Include per-model comparison and the selected best model rationale.
The three models must be genuinely evaluated ML approaches (documented and justified).

## 6. Notebook Contract

Required notebook paths:
- `notebooks/01_air_pollution_regression.ipynb`
- `notebooks/02_forest_cover_classification.ipynb`
- `notebooks/03_plant_disease_classification.ipynb`

Rules:
- Executable from a clean kernel (Restart Kernel + Run All) in the project environment.
- Retain real outputs and visualizations after execution.
- Contain: problem statement, dataset source/attribution, data loading, data quality checks,
  EDA/visualization, preprocessing, train/val/test split, 6/6/3 model evaluations, hyperparameter
  tuning, final test evaluation, comparison table, saved artifact/metadata export, and conclusions.
- No fabricated outputs.
- Lifecycle: an A0 scaffold notebook may be clearly marked PENDING with honest no-results status;
  once implemented, the notebook must contain real executed outputs and must not be required to
  retain scaffold-only "pending" markers.

## 7. Frontend & Web Backend Contract (A4, updated in A4-CP01)

> **Architecture update (A4-CP01):** Following owner approval, **Streamlit is replaced** by a
> decoupled full-stack web application:
> - **Backend (`backend/`, implemented in A4-CP01):** Python 3.11.x + FastAPI + Uvicorn REST API
>   exposing `/api/v1/*` (see `docs/API_CONTRACT.md` and `docs/WEB_ARCHITECTURE.md`).
>   It loads accepted artifacts read-only and delegates directly to `src.regression.inference.predict`,
>   `src.classification.inference.predict`, and `src.images.inference.predict` with no preprocessing
>   reimplementation, no silent caching, and no monkeypatching.
> - **Frontend (`frontend/`, planned for future A4 checkpoints):** One integrated, responsive
>   **English** React + Vite + TypeScript + Tailwind CSS + Recharts application calling relative
>   `/api/v1/*` endpoints (via Vite dev proxy in development; static bundle served by FastAPI later).
> - Historical A0 reference: the A0 plan originally proposed a root `app.py` Streamlit entry point;
>   that design is superseded by `backend/main.py` + future `frontend/` while keeping all A1/A2/A3
>   artifact and inference contracts in sections 1–6 completely unchanged.

- The backend and future frontend must consume artifacts strictly through the project inference
  modules/contract paths — no hard-coded training logic or fabricated metrics/confidence.
- Missing, corrupted, or invalid artifacts must fail cleanly (structured HTTP `503` in the API,
  clear user-facing message in the future UI, never a crash traceback or fake prediction).

## 8. Contract Change Control

- A0 establishes this contract. A1/A2/A3 may propose clarifications via their handoff reports.
- Breaking contract changes require central review and an explicit doc update in the same PR.
