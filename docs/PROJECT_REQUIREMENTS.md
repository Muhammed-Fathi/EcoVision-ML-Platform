# EcoVision — Project Requirements (A0 Foundation)

## 1. Purpose

EcoVision is an academic supervised machine learning platform that combines three course projects
into one integrated Streamlit application, with reproducible notebooks, documented datasets, and
evidence-based evaluation.

This document captures the project requirements and grading rubric used to plan and accept work.
It is a foundation artifact: it defines what must be delivered; it does **not** claim that the
ML work is already completed.

## 2. Scope (Academic / Required)

### Project 1 — Air Pollution Forecasting (A1)
- **Type:** Structured supervised regression.
- **Dataset (approved):** Beijing Multi-Site Air Quality Dataset (UCI).
- **Required model count:** Exactly **six (6)** evaluated ML algorithms.
- **Deliverables:** executable notebook, data quality report, preprocessing, EDA/visualization,
  model training, hyperparameter tuning, evaluation, comparison table, saved best artifact,
  inference module, tests, handoff report.

### Project 2 — Forest Cover Classification (A2)
- **Type:** Structured supervised multiclass classification.
- **Dataset (approved):** Covertype Dataset (UCI).
- **Required model count:** Exactly **six (6)** evaluated ML algorithms.
- **Deliverables:** same deliverable class as A1, scoped to classification.

### Project 3 — Plant Disease Image Classification (A3)
- **Type:** Unstructured image supervised multiclass classification.
- **Dataset (approved):** PlantVillage Dataset (Hugging Face / original PlantVillage source).
- **Required model count:** Exactly **three (3)** evaluated ML algorithms.
- **Deliverables:** same deliverable class as A1/A2, scoped to image classification.

### Integrated Deployment
- **Type:** One integrated **English** Streamlit application.
- **Scope:** loads the selected/best project artifacts and exposes inference for all three projects.
- **Constraint:** no unnecessary enterprise architecture (no Docker/DB/auth/TensorFlow/PyTorch unless
  explicitly approved later).

### Academic Deliverables (Overall)
- Source code
- Datasets for all three projects (acquired/verified/documented; preserved for academic submission)
- Executed Jupyter notebooks (real outputs and visualizations retained)
- Model evaluation and hyperparameter tuning evidence
- Deployment (integrated Streamlit app)
- A combined 15-minute presentation

## 3. Grading Rubric

### 3.1 Regression — Project 1 (Air Pollution Forecasting)

| Component | Marks |
|---|---:|
| Problem understanding | 0.5 |
| Exploration, preprocessing, visualization | 0.5 |
| Six models | 3.0 |
| Hyperparameter tuning | 0.5 |
| Evaluation | 0.5 |
| **Total** | **5.0** |

### 3.2 Structured Classification — Project 2 (Forest Cover Classification)

| Component | Marks |
|---|---:|
| Problem understanding | 0.5 |
| Exploration, preprocessing, visualization | 0.5 |
| Six models | 3.0 |
| Hyperparameter tuning | 0.5 |
| Evaluation | 0.5 |
| **Total** | **5.0** |

### 3.3 Image Classification — Project 3 (Plant Disease Image Classification)

| Component | Marks |
|---|---:|
| Problem understanding | 0.5 |
| Exploration, preprocessing, visualization | 0.5 |
| Three models | 3.0 |
| Hyperparameter tuning | 0.5 |
| Evaluation | 0.5 |
| **Total** | **5.0** |

### 3.4 Deployment

| Component | Marks |
|---|---:|
| Integrated Streamlit deployment (all three projects) | 5.0 |
| **Total** | **5.0** |

### 3.5 Overall Total

| Area | Marks |
|---|---:|
| Regression (A1) | 5.0 |
| Structured classification (A2) | 5.0 |
| Image classification (A3) | 5.0 |
| Deployment | 5.0 |
| **Grand total** | **20.0** |

## 4. Presentation & Team Constraints

- **Presentation length:** 15 minutes for **all projects combined**.
- **Discussion dates:** December 20-21, 2026.
- **Maximum team size:** Five (5).

## 5. Mandatory Engineering / Academic Rules

- Use `random_state=42` wherever applicable.
- Keep training and analysis primarily in notebooks.
- Fit all learned preprocessing on **training data only**.
- Never select models or tune hyperparameters using the held-out test set.
- Use original, understandable code. Document dataset and methodology attribution.
- Follow instructor rules for AI-assisted work; require team review.
- Do not fabricate trained models, metrics, figures, or executed notebook outputs.
- Do not commit secrets, credentials, tokens, `.venv`, caches, or large raw dataset payloads.
- Verify actual dataset counts, versions, licenses, and hashes before training acceptance.

## 6. Required Notebook Paths (Contract)

- `notebooks/01_air_pollution_regression.ipynb`
- `notebooks/02_forest_cover_classification.ipynb`
- `notebooks/03_plant_disease_classification.ipynb`

Notebooks must be executable from a clean kernel and must retain real outputs/visualizations
after execution (this is satisfied during implementation sessions, not claimed by A0).

## 7. A0 Status

A0 establishes the foundation (structure, contracts, docs, environment verification).
**No model training, no dataset acquisition, no deployment completion, and no final presentation
artifact is claimed as completed in A0.**
