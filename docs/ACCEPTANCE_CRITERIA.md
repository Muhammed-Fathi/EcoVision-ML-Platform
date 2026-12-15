# EcoVision — Acceptance Criteria (A0 Foundation)

## 1. Evidence Rule

No item is marked **PASS** without actual command output or file evidence. Items not executed are
marked **NOT RUN** / **PENDING** with an explicit reason. No fabricated results.

## 2. A0 Foundation Acceptance (This Checkpoint)

### 2.1 Repository / Branch Identity
- [ ] Repository identity verified as `Muhammed-Fathi/EcoVision-ML-Platform-Dev`.
- [ ] Remote URL matches expected repository.
- [ ] Base commit `4f4469984de97db6e78be642b6a2268d8ee5db14` is present in history.
- [ ] Current execution branch name reported exactly.
- [ ] Execution branch ancestry contains the expected base SHA.
- [ ] Working tree was clean at entry (or any pre-existing dirt is reported).
- [ ] No work committed to `main`; no PR merged; no force-push.

### 2.2 Required Structure
- [ ] Required top-level files exist: `README.md`, `requirements.txt`, `.gitignore`, `.gitattributes`, `.python-version`.
- [ ] Required directories exist: `data/{air_quality,forest_cover,plant_disease}`, `notebooks/`, `src/{regression,classification,images}`, `models/{regression,classification,images}`, `results/{regression,classification,images}`, `scripts/`, `tests/{regression,classification,images}`, `frontend/{pages,assets}`, `presentation/`, `docs/evidence/A0/`.
- [ ] `data/DATA_SOURCES.md` exists and documents approved sources + pending verification.
- [ ] Required notebook paths exist (as honest scaffolds; not claimed as executed training notebooks).
- [ ] `.gitkeep` used only where needed; Python packages use `__init__.py`.

### 2.3 Environment
- [ ] Python 3.11.x available and recorded.
- [ ] Fresh `.venv` created.
- [ ] `requirements.txt` + `constraints.txt` installed successfully in a fresh Python 3.11 venv.
- [ ] `pip check` passes (no broken requirements).
- [ ] Required dependency imports succeed.
- [ ] Python/package versions recorded.
- [ ] OS and available resources recorded.
- [ ] Windows CMD and Linux setup commands documented.
- [ ] `.venv` is not committed.

### 2.4 Contracts / Documentation
- [ ] `docs/PROJECT_REQUIREMENTS.md` contains the rubric, totals (20 marks), presentation (15 min), discussion dates (Dec 20-21, 2026), max team size (5).
- [ ] `docs/ENGINEERING_PLAN.md` defines phases, ownership boundaries, and pending work.
- [ ] `docs/INTERFACE_CONTRACT.md` defines artifact contract, inference entry points, `predict(input_data)`, input/output schemas, and evaluation rules.
- [ ] `docs/ACCEPTANCE_CRITERIA.md` (this file) is concrete and evidence-based.
- [ ] `docs/ENVIRONMENT.md` documents setup, verification, and actual A0 results.
- [ ] Documentation is internally consistent and marks unimplemented work as pending.
- [ ] No claim of completed training or deployment.

### 2.5 Code / Test Foundation
- [ ] `src/regression/inference.py`, `src/classification/inference.py`, `src/images/inference.py` exist and expose `predict(input_data)`.
- [ ] Inference stubs are honest (no fake predictions/confidence) and raise clear errors when artifacts/metadata are missing or invalid.
- [ ] `scripts/check_environment.py` exists and runs.
- [ ] Foundation tests exist and pass.
- [ ] No fake trained models, fabricated result CSV/metrics/confidence values, or placeholder notebooks presented as completed work.

### 2.6 Security / Hygiene
- [ ] No credentials, tokens, secrets, or private keys committed.
- [ ] No `.venv`, caches, downloaded packages, or raw dataset payloads committed.
- [ ] `.gitignore` covers required exclusions.
- [ ] No files exceeding GitHub limits added.

### 2.7 Publication / Evidence
- [ ] Actual verification evidence saved under `docs/evidence/A0/`.
- [ ] Changes committed on the authorized execution branch only.
- [ ] Draft PR opened targeting `central/integration` (if permissions allow).
- [ ] Remote HEAD SHA verified by readback.
- [ ] Final handoff includes required fields and actual command outputs.

## 2.8 A0 R1 Bounded Corrections (This Pass)

- [ ] C01: No decision_function-to-probability conversion; no `confidence=1.0` placeholder; confidence is `null` when `predict_proba` is unavailable.
- [ ] C02: Notebook lifecycle validation accepts honest scaffolds and executed implementation notebooks; generic suite does not require `pending` for completed notebooks.
- [ ] C03: Missing metadata/invalid JSON/wrong project/missing required schema fields fail clearly; no silent metadata fallback.
- [ ] C04: `model.classes_` is authoritative; explicit class-ID-to-label mapping required when names differ; ambiguous/incomplete/duplicate mappings rejected.
- [ ] C05: Fresh venv verified with requirements + constraints; datasets local functional smoke passes; PlantVillage metadata request reported honestly.
- [ ] C06: Contract clarifications applied (A1 one-hour-ahead PM2.5, A2 class mapping/one-hot, A3 explicit preprocessing/no fake confidence, metadata revision semantics, frontend `app.py` entry point).

## 3. Downstream Acceptance (A1/A2/A3 — NOT evaluated in A0)

Each implementation session must additionally satisfy:

- Dataset acquired via project script from approved source; checksums/hashes recorded.
- Data quality before/after report produced.
- Train/validation/test split documented with counts; `random_state=42`.
- Exactly the required number of models evaluated (A1=6, A2=6, A3=3).
- Hyperparameter tuning performed (not on test set).
- Final held-out test evaluation reported with actual metrics.
- `model_comparison.csv`, `data_quality.json`, `split_summary.json`, `handoff.md` produced.
- Best model saved as `models/<project>/best_model.joblib` with `metadata.json`.
- `predict(input_data)` works against the saved artifact.
- Automated prediction tests pass.
- Notebook executed from clean kernel with real outputs/visualizations retained.
- No dataset substitution without central approval.

## 4. A4 Full-Stack Web Application Acceptance

### 4.1 A4-CP01 — Architecture Migration & Production Backend
- [ ] Streamlit removed from active dependencies, checks, and architecture after owner approval (replaced by React + Vite + TS + Tailwind + Recharts frontend plan and FastAPI + Uvicorn backend).
- [ ] Protected A1/A2/A3 artifacts, `src/*`, `results/*`, `notebooks/*`, `data/*`, and `docs/evidence/{A0,A1,A2,A3}/` remain unmodified with verified SHA-256 hashes.
- [ ] `backend/` REST API serves `/api/v1/{health,models,datasets,predict}` with Swagger `/docs` and OpenAPI `/openapi.json`.
- [ ] Read-only artifact registry checks file existence, size, SHA-256, and metadata validity without startup downloads/training/`joblib.load`.
- [ ] All 3 prediction endpoints delegate directly to `src.<project>.inference.predict` with bit-exact parity against direct inference.
- [ ] All 15 required model families (6/6/3) and scientific qualifications (including A1 provenance discrepancy and A3 lab-vs-field limitation) are exposed accurately.
- [ ] Security controls verified: CORS allowlist, bounded image upload (413/415/422), decompression-bomb guard, allowlisted PNG traversal rejection, structured errors without stack traces.
- [ ] Fresh Python 3.11 `.venv` passes `pip check`, `scripts/check_environment.py`, and `tests/backend/` (with any pre-existing protected-scope test failure reported honestly).
- [ ] Real `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` verified with recorded timings and graceful shutdown.

### 4.2 Later A4 Checkpoints (NOT evaluated in A4-CP01)
- One integrated, responsive English React + Vite + TypeScript + Tailwind + Recharts frontend in `frontend/` runs locally against `/api/v1/*`.
- Missing-artifact and error states handled gracefully in the UI.
- End-to-end browser verification, Windows CMD execution (if run), and deployment checks captured.

## 5. Final Disposition Values

- A0 / R1: `A0_FOUNDATION_PENDING_INDEPENDENT_REVIEW`, `A0_R1_PENDING_INDEPENDENT_REVIEW`, `A0_FOUNDATION_BLOCKED`.
- A4-CP01: `A4_CP01_BACKEND_PUBLISHED_PENDING_CENTRAL_REVIEW`, `A4_CP01_BACKEND_PARTIALLY_COMPLETE`, `A4_CP01_BACKEND_BLOCKED`.
