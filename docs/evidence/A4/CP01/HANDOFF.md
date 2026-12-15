# EcoVision — A4-CP01 Handoff Report

**Checkpoint:** A4-CP01 — Full-Stack Architecture Migration and Production Backend  
**Disposition:** `A4_CP01_BACKEND_PUBLISHED_PENDING_CENTRAL_REVIEW` *(pending push + remote readback; see final response block for verified publication SHA)*  
**Date:** 2026-12-14 (UTC)  
**Verified Platform:** Debian GNU/Linux 12 (bookworm), kernel `6.1.158+`, 2 CPUs, 3.8 GiB RAM, Python `3.11.2`  
**Windows Execution:** **PENDING** (CMD commands documented in `docs/WEB_ARCHITECTURE.md`, not executed in this Linux sandbox)

---

## 1. Repository, Branch, and Ancestry Verification

| Field | Value |
| --- | --- |
| Repository | `Muhammed-Fathi/EcoVision-ML-Platform-Dev` |
| Remote `origin` | `https://github.com/Muhammed-Fathi/EcoVision-ML-Platform-Dev.git` |
| Execution Branch | `arena/cf720020-ecovision-ml-platform-dev` |
| Starting `HEAD` (base) | `8a860ca3bbd6eda7317f4cd5d6662fb4598e1a9a` |
| Starting Tree | `f8497ad8ce5ae4488dbd64489e94acd94a856f3f` |
| Protected `main` ref | `4f4469984de97db6e78be642b6a2268d8ee5db14` (ancestor of HEAD) |
| A1 Ancestor | `6363bcdb` (ancestor of HEAD) |
| A2 Ancestor | `bfccc7fe` (ancestor of HEAD) |
| A3 Ancestor | `78bc8d5b` (ancestor of HEAD) |
| Initial working tree | Clean |

---

## 2. Protected Artifact Integrity (Unchanged)

All accepted models and metadata files were verified before and after A4-CP01 changes
(`docs/evidence/A4/CP01/protected_artifacts_verification.json`). `git diff` across all protected
namespaces (`models/`, `results/`, `notebooks/`, `src/{regression,classification,images}/`, `data/`,
`docs/evidence/{A0,A1,A2,A3}/`, `tests/{regression,classification,images}/`) is **empty**.

| Artifact | Bytes | SHA-256 | Git Blob ID | Verified |
| --- | ---: | --- | --- | --- |
| `models/regression/best_model.joblib` | `50036225` | `28b84ba98069bedff7afc48112ae1762ef94310027d80ce55a3048737518b002` | `c8f3ec3d45f74f482c7956eeb265e0e0ee650ca5` | PASS |
| `models/classification/best_model.joblib` | `14088049` | `f208b9803aaac05cfdcd522ec7244133fefd7493436ce121cd15533fd8008912` | `b207879f0c9fd6410bc64f3e2e094f0d076493bb` | PASS |
| `models/images/best_model.joblib` | `90406263` | `fa520efffc1e9f701a4572f822b594e9c6c03812885b47767652c971ff7e7f13` | `e4919288b7680ebbf2a75a6abe1c0d6b7c2d6644` | PASS |
| `models/regression/metadata.json` | `14493` | `d218622f992d613477bac9956724eea4609ecad614fc7ca7a18373c533e04229` | `374b576e32f4061447e4e8e66b751b7010456cf7` | PASS |
| `models/classification/metadata.json` | `12729` | `8d4d6a89818383a5c1bf6478e44df1fd25a39d8e5921a730f4b706ef1c68871c` | `dd407d58dc7e54d85a72314d560810ea0307a3f3` | PASS |
| `models/images/metadata.json` | `23512` | `c8934aa31947ea58dc1f575b191768d39c1f619cb057633d918ac2bf3e64d9f0` | `67274e69cda6783ad4c705919642a338e8a8d94d` | PASS |

Note on `results/images/handoff.md`: contains a cp1252 em-dash byte (`0x97`); left completely
unmodified because it is protected. Backend reporting does not read `handoff.md`.

---

## 3. Architecture Migration & Dependency Changes

- **Streamlit removed:** Audited zero Python `streamlit` imports across the repo. Removed
  `streamlit==1.40.1` from `requirements.txt`, `scripts/check_environment.py`, and
  `tests/test_foundation_structure.py`. Verified absent via `pip show streamlit` in a brand-new
  rebuilt `.venv/`. (Retained `.gitignore` entry `.streamlit/secrets.toml` strictly as secret hygiene.)
- **ML pins preserved unchanged:** `numpy==2.0.2`, `pandas==2.2.3`, `scipy==1.14.1`,
  `scikit-learn==1.5.2`, `joblib==1.4.2`, `Pillow==10.4.0`, `scikit-image==0.24.0`,
  `datasets==3.1.0`, `huggingface_hub==0.26.2`.
- **Backend pins added:** `fastapi==0.115.6`, `uvicorn==0.34.0`, `pydantic==2.10.4`,
  `python-multipart==0.0.20`, `httpx==0.28.1`, plus `starlette==0.41.3` in `constraints.txt`.
- **Fresh `.venv` checks:**
  - `python -m pip check`: **No broken requirements found.** (`pip_check.txt`)
  - `python scripts/check_environment.py`: **72/72 checks passed, 0 failed.** (`check_environment.txt`)

---

## 4. Delivered Backend (`backend/`) & API Verification

Implemented 20 Python modules across `backend/{__init__,main,config}.py`,
`backend/schemas/{__init__,common,regression,classification,images}.py`,
`backend/services/{__init__,artifacts,predictions,examples,results}.py`, and
`backend/routers/{__init__,health,models,datasets,regression,classification,images}.py`.

Documentation added/updated: `docs/WEB_ARCHITECTURE.md`, `docs/API_CONTRACT.md`, `README.md`,
`docs/ENGINEERING_PLAN.md`, `docs/INTERFACE_CONTRACT.md`, `docs/ACCEPTANCE_CRITERIA.md`,
`docs/ENVIRONMENT.md`.

### Real Uvicorn Server Verification
Executed `.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --log-level info`
(`real_server_verification.json`, `uvicorn_server_output.txt`):
- 41 live HTTP requests executed with expected status codes (200 on valid endpoints + `/docs` +
  `/openapi.json` + allowlisted PNG figure; 400 on URL-encoded traversal; 404 on unknown project;
  422 on invalid regression/classification/corrupt image; 415 on unsupported MIME).
- Clean graceful shutdown (`Finished server process [1972]`).

### Direct-Inference Bit-Exact Parity (`direct_inference_parity.json`)
Verified real PlantVillage test samples fetched temporarily to `/tmp/ecovision_pv_sample_{1,2}.jpg`
(matched byte-for-byte against `data/plant_disease/manifest.json` SHA-256 digests; NOT committed):

| Project / Input | Direct `src.*.inference.predict` | HTTP API Result | Abs Diff | HTTP Elapsed (ms) |
| --- | --- | --- | ---: | ---: |
| `regression` (`Aotizhongxin`, `2015-06-01 12:00:00`) | `127.08629585102739` | `127.08629585102739` | `0.0` | `1741.88` |
| `classification` (example 1) | `Aspen` | `Aspen` (class `5`) | `0.0` max prob | `432.33` |
| `images` sample 1 (`Apple___Apple_scab/...3334.JPG`) | `Apple___Apple_scab` (`0.14556820512820512`) | `Apple___Apple_scab` (`0.14556820512820512`) | `0.0` | `3378.04` |
| `images` sample 2 (`Apple___Apple_scab/...3287.JPG`) | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` (`0.12246415808481054`) | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` (`0.12246415808481054`) | `0.0` | `3305.57` |

*(Note: sample 2 is genuinely misclassified by the accepted A3 Random Forest; preserved honestly.)*

### Measured Load vs Inference Timings (`inference_timings.json`)
No silent caching or monkeypatching was introduced. Concurrency is bounded via
`BoundedSemaphore(1)` (configurable via `ECOVISION_MAX_CONCURRENT_INFERENCES`):

| Project | Artifact Size | First `joblib.load` | Reload `joblib.load` | `src.predict` (2nd) |
| --- | ---: | ---: | ---: | ---: |
| `regression` | 50.0 MB | `1743.69 ms` | `947.22 ms` | `1025.68 ms` |
| `classification` | 14.1 MB | `346.37 ms` | `371.17 ms` | `369.70 ms` |
| `images` | 90.4 MB | `3474.84 ms` | `3252.26 ms` | `3423.33 ms` |

---

## 5. Automated Test Results

- **Baseline (pre-edit, original A0 venv):** `1 failed, 241 passed, 17 skipped, 4 warnings in 15.94s`.
- **Backend suite (`tests/backend/`, fresh venv):** **`22 passed, 1 warning in 18.27s`** (`pytest_backend.txt`).
  Covers all 23 required verification categories: liveness, readiness, artifact SHA-256 verification,
  missing/corrupt artifacts, invalid metadata, real regression/classification/image predictions,
  invalid histories/wilderness/soil/corrupt/empty/unsupported/oversized/pixel-limit uploads,
  `decision_function`-only null confidence end-to-end check, metric parity across 15 model families,
  datasets/qualifications reporting, unknown project 404, traversal & symlink escape rejection,
  CWD-independent paths, structured errors without stack traces, OpenAPI/Swagger, and direct parity.
- **Full regression suite (`pytest -q`, fresh venv):** **`1 failed, 263 passed, 17 skipped, 5 warnings in 32.63s`** (`pytest_full.txt`).
  - **Pre-existing protected-scope failure (NOT caused by A4-CP01):**
    `tests/images/test_r2_portability.py::test_qualification_preparation_and_execution_input_fail_closed`
    (`src/images/local_qualification.py:80` raises `ValueError: Expected source notebook lifecycle marker not found`
    because A3 R2 replaced the pending scaffold marker in `notebooks/03_plant_disease_classification.ipynb`).
    Protected files `src/images/`, `notebooks/`, and `tests/images/` were intentionally left untouched.

---

## 6. Documented Scientific Qualifications Preserved

1. **A1 (`regression`):** 6 model families evaluated (persistence baseline separated). Selected `Random Forest`: val RMSE `19.981166`, R² `0.940342`; full test (`n=61,711`) RMSE `20.119411`, MAE `10.144123`, R² `0.9529531516123045`; matched test (`n=61,238`) RF RMSE `19.871443` vs persistence `21.404460`. Prior test exposure during development; CC BY 4.0 mirror unverified. **Provenance discrepancy preserved verbatim:** `models/regression/metadata.json` records `training_source_revision=202171f7af48fa2db262b103b079ffec9bf576d6` (pre-R1) alongside `trained_at=2026-12-14T18:48:00Z` / R1 commit `6363bcdb`.
2. **A2 (`classification`):** 6 model families evaluated (majority baseline separated). Selected `HistGradientBoosting`: val acc `0.945784`, macro F1 `0.931536`; test acc `0.9469088489076556`, bal acc `0.921385`, macro F1 `0.933206`, weighted F1 `0.946792`. No spatial generalization guarantee; prior smoke-run exposure; `model_comparison.csv` exports `val_macro_precision` (`0.9426` vs exact `0.94261985...`) and `val_macro_recall` to 4 decimal places.
3. **A3 (`images`):** 3 model families evaluated. Selected `RandomForestClassifier` (1808-d `hog_color_texture`, `has_predict_proba=true`): val acc `0.809153`, macro F1 `0.710916`; test acc `0.7986472424557752`, macro F1 `0.7046084561133746`, weighted F1 `0.780913`. **Laboratory PlantVillage only** (not independently validated on field photography); CP03/R1 exposure; inferred leaf groups leave `1,344` unverified non-singleton images, `8,869` singleton images, and `2` ambiguous `Tomato___Late_blight` candidates. Raw PlantVillage images are not redistributed (`inventory` stripped from dataset API response; `image_available_locally: false` on examples).

---

## 7. Explicitly NOT Completed in A4-CP01

- Final React + Vite + TypeScript + Tailwind CSS + Recharts frontend (`frontend/` remains placeholder).
- Browser UI / E2E / visual responsive verification.
- Windows CMD runtime execution (commands documented; not executed on Linux sandbox).
- Integrated production static serving / deployment.
- Resolution of the pre-existing protected A3 `test_r2_portability.py` failure (requires separate owner authorization to touch `tests/images/` or `src/images/`).

---

## 8. Tracked Evidence Files (`docs/evidence/A4/CP01/`)

- `HANDOFF.md` (this file)
- `pip_check.txt`
- `pip_freeze.txt`
- `check_environment.txt`
- `pytest_backend.txt`
- `pytest_full.txt`
- `real_server_verification.json`
- `direct_inference_parity.json`
- `inference_timings.json`
- `uvicorn_server_output.txt`
- `protected_artifacts_verification.json`
