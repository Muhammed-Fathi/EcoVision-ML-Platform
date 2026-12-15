# EcoVision — Engineering Plan (A0 Foundation)

## 1. Objective

Deliver an academic, reproducible EcoVision ML platform with three supervised ML projects and one
integrated English Streamlit app, while keeping the implementation understandable, reviewable, and
within course requirements.

## 2. Guiding Constraints

- **Academic-first:** satisfy the rubric; avoid unnecessary enterprise architecture.
- **Original & understandable:** prefer clear, reviewable code over abstraction-heavy frameworks.
- **Reproducible:** pinned dependencies, deterministic splits (`random_state=42`), documented commands.
- **Honest evidence:** no fake models, no fabricated metrics/figures, no "executed" claims without outputs.
- **Separation of concerns:** each project owns its namespace; shared contract is minimal and explicit.
- **Safety:** no secrets/credentials committed; no large raw datasets committed; verify licenses/hashes.

## 3. Phase Plan

| Phase | Session | Scope | Owner namespace | Status |
|---|---|---|---|---|
| A0 | Foundation | Repo structure, contracts, docs, env setup/verification, evidence, bounded R1 corrections | repo-wide foundation | Completed (ancestor of HEAD) |
| A1 | Regression | Beijing air-quality acquisition, QA, EDA, 6 models, tuning, evaluation, artifact, inference, tests, handoff | `src/regression`, `data/air_quality`, `models/regression`, `results/regression`, `tests/regression`, notebook 01 | Completed (ancestor `6363bcdb`; protected) |
| A2 | Structured classification | Covertype acquisition, QA, EDA, 6 models, tuning, evaluation, artifact, inference, tests, handoff | `src/classification`, `data/forest_cover`, `models/classification`, `results/classification`, `tests/classification`, notebook 02 | Completed (ancestor `bfccc7fe`; protected) |
| A3 | Image classification | PlantVillage acquisition, QA, EDA, 3 models, tuning, evaluation, artifact, inference, tests, handoff | `src/images`, `data/plant_disease`, `models/images`, `results/images`, `tests/images`, notebook 03 | Completed (ancestor `78bc8d5b`; protected) |
| A4-CP01 | Backend & Architecture Migration | Replace Streamlit with FastAPI + Uvicorn REST backend (`backend/`), read-only artifact registry, `/api/v1/*`, backend tests, architecture/API docs | `backend/`, `tests/backend/`, `docs/evidence/A4/CP01/`, shared docs/env | **IN REVIEW (pending central review)** |
| A4 (later CPs) | Frontend / Integration / Deployment | Responsive English React + Vite + TypeScript + Tailwind + Recharts frontend in `frontend/`, end-to-end browser verification, static serving, presentation | `frontend/`, `presentation/`, integration | PENDING |
| A5 | Final review / packaging | Independent review, final evidence bundle, submission-ready verification | repo-wide | PENDING |

> Note on Streamlit deprecation: Streamlit was originally planned in A0, then explicitly rejected
> by the owner in A4-CP01 in favor of the React + FastAPI architecture documented in
> `docs/WEB_ARCHITECTURE.md`. Original academic rubric requirements remain unchanged in
> `docs/PROJECT_REQUIREMENTS.md`.

> Session labels (A0-A5) are planning labels for this conversation; actual execution is gated by
> central review and the branch/PR workflow.

## 4. Work Boundaries (Per Project)

Each implementation session must stay within its namespace unless a contract change is centrally approved:

- **A1:** `data/air_quality/`, `src/regression/`, `models/regression/`, `results/regression/`, `tests/regression/`, `notebooks/01_air_pollution_regression.ipynb`
- **A2:** `data/forest_cover/`, `src/classification/`, `models/classification/`, `results/classification/`, `tests/classification/`, `notebooks/02_forest_cover_classification.ipynb`
- **A3:** `data/plant_disease/`, `src/images/`, `models/images/`, `results/images/`, `tests/images/`, `notebooks/03_plant_disease_classification.ipynb`

Shared files (`requirements.txt`, `constraints.txt`, shared docs, frontend integration, root `app.py`) require coordination and should
be changed only when necessary, with evidence.

## 5. Branch / PR Workflow (Operational)

- `main` is the default branch; **no direct commits**.
- `central/integration` is the logical integration target (currently at the same base as `main`).
- Arena execution work happens on an Arena-generated execution branch (this session: `arena/4d5c304a-ecovision-ml-platform-dev`, branched from `4f4469984de97db6e78be642b6a2268d8ee5db14`).
- Push only to the authorized execution branch. Do **not** merge PRs. Do **not** force-push.
- Open a **draft PR** targeting `central/integration` when permissions allow.
- Independent central engineering review is required before acceptance/merge.

## 6. Dataset & Artifact Policy

- Approved sources only (see `data/DATA_SOURCES.md`); no substitutions without central approval.
- Raw datasets are acquired locally by project scripts; payloads are not committed.
- Each project produces: checksum manifest, before/after data quality report, split summary,
  hyperparameter search results, validation+test metrics, model comparison CSV, actual figures,
  saved best-model artifact, inference module, input schema doc, automated prediction tests,
  evidence-based handoff report.
- File size check before commit; do not commit files exceeding GitHub limits. Use documented
  external storage for large academic-submission datasets. Git LFS only if available and approved.

## 7. Quality Gates (Per Session)

A session is **not** PASSed without actual evidence. Minimum gates:

1. Identity/branch/base verification recorded.
2. Clean, reviewable diff limited to scope.
3. Commands executed and outputs captured (no untested claims).
4. Tests/checks relevant to scope pass.
5. No secrets / no fabricated artifacts / no oversized accidental commits.
6. Handoff report with SHAs, changed files, blockers, unverified items.

## 8. A0 Deliverable (This Session)

- Verified repo identity and base.
- Required directory structure.
- Pinned `requirements.txt` + `constraints.txt` and `.python-version`.
- `.gitignore` / `.gitattributes` hardened for the project.
- Foundation docs (`PROJECT_REQUIREMENTS`, `ENGINEERING_PLAN`, `INTERFACE_CONTRACT`,
  `ACCEPTANCE_CRITERIA`, `ENVIRONMENT`).
- Dataset source record (`data/DATA_SOURCES.md`).
- Minimal importable package skeleton + inference contract stubs.
- Environment check script.
- Basic contract tests.
- Actual environment + verification evidence under `docs/evidence/A0/`.
- Draft PR to `central/integration` (if permitted).

## 9. Known Deferrals (Explicit)

- Dataset acquisition/verification/hashes — deferred to A1/A2/A3.
- Model training/tuning/evaluation — deferred to A1/A2/A3.
- Executed notebook outputs — deferred to A1/A2/A3.
- Streamlit end-to-end deployment — deferred to A4.
- Final presentation slides/content — deferred to A4/A5.
