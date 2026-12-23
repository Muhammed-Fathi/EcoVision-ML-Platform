# EcoVision ML Platform

EcoVision is an end-to-end supervised machine learning platform that integrates three environmental
ML systems into a single English web application: a **Python 3.11 + FastAPI + Uvicorn** backend
serving a compiled **React 18 + Vite 5 + TypeScript + Tailwind CSS + Recharts + Framer Motion**
frontend from one local port (`http://127.0.0.1:8000`).

1. **A1 — Air Pollution Forecasting** (Beijing Multi-Site Air Quality Dataset, UCI 501 — next-hour PM2.5 regression, 6 evaluated ML families + separate Persistence baseline)
2. **A2 — Forest Cover Classification** (UCI Covertype Dataset, UCI 31 — 7-class classification, 6 evaluated ML families + separate Majority reference baseline)
3. **A3 — Plant Disease Image Classification** (PlantVillage `raw/color`, 14 crops / 38 classes — classical feature-extraction image classification, 3 evaluated ML families)

> **Release-Readiness Status (A5.2 Checkpoint — Feature Development Frozen):**
> - Approved model artifacts (`models/*/best_model.joblib` and `metadata.json`) are SHA-256 pinned, unmodified, and served verbatim through `src/*/inference.py` (`0.0` prediction diff vs direct Python inference).
> - Experimental plant-disease uncertainty thresholding (`t=0.20`, CP02 candidate) is **strictly disabled by default** (`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false`). Production policy activation is **NOT authorized**.
> - **Browser E2E qualification status:** The Linux build sandbox has no Chromium/Chrome/Firefox/Edge binary installed, so real-browser Playwright runtime execution is **`NOT_RUN`** in Arena. The owner previously reported `ecovision.spec.ts` `6 passed (49.7s)` on Windows Chrome at `2707dc30...`; execution of the consolidated `frontend/e2e/cp04_acceptance.spec.ts` suite in **Mode A** and **Mode B** on Windows remains required before final release sign-off.
> - **Public repository (`EcoVision-ML-Platform`):** the initial public baseline was `f3690623d8249bcc54b274c9d113f6bc42c30019`. The reviewed A6 code/evidence overlay was subsequently published at `09dd2299f63db3b56be06f8ef3126582e698f7d3`. The CP07 manifest documents that historical export; baseline `LICENSE` and `THIRD_PARTY_NOTICES.md` are preserved byte-for-byte. No neural checkpoint, case index, raw datasets or reviewed enabled policy were published.
> - **CP07 A6 final closeout:** the Plant Disease Neural Knowledge Base code and aggregate reports are published. Owner-local Windows/Chrome experimental acceptance with real artifacts is documented. The production policy candidate remains **disabled**; neural artifacts are staged locally outside Git (see `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`).

---

## Key Features

- **Air Quality Intelligence (`/air-quality`):** 1-hour-ahead PM2.5 forecasting (`µg/m³`) across 12 Beijing sites using **exact 168 consecutive trailing hourly records** (`t-168h..t-1h`, Beijing local time UTC+8). Supports demo replay, opt-in local historical archive browsing (with actual-vs-predicted `Abs Error` held outside model input), target-free CSV/JSON templates, custom CSV/JSON import with strict leakage rejection, and JSON/CSV prediction exports.
- **Forest Cover Intelligence (`/forest-cover`):** 7-class UCI Covertype classification from 54 cartographic features (10 continuous, 4 wilderness area flags, 40 soil types). Supports curated examples, opt-in local `covtype.data` random/class-filtered browsing (`Split: unknown`), automatic clearing of ground truth on manual edit (`Not Scored`), target-free CSV/JSON templates, automatic `Cover_Type` stripping on custom imports, and JSON/CSV exports.
- **AI Plant Scanner (`/plant-disease`):** 38-class PlantVillage leaf image classification (`1808-d` classical HOG/color/texture features -> `RandomForestClassifier`), plus the opt-in **A6 Neural Knowledge** workspace (disabled by default) with retrieval-grounded supported/uncertain/unavailable decisions — see the A6 section below. Supports drag-and-drop custom image upload (default tab), opt-in local PlantVillage browsing with paginated server-side JPEG thumbnails (`160 px` LRU cache) and random selection, verified split provenance (`split_manifest.csv`), Scientific Limitations disclosure panel, abstention-safe JSON/CSV exports & local browser history (suppressed predicted class, plant, disease, healthy/diseased status, and `raw_backend_*` fields when abstained), and opt-in experimental uncertainty mode.
- **Model Analytics (`/performance`):** Leaderboards, validation-vs-test comparisons, sortable metric table across all 15 evaluated ML families (reference baselines kept strictly separate).
- **Data Explorer (`/datasets`):** Quality reports, exact split counts, lazy-loaded figures, and dataset attribution.
- **Security & Locality:** Opt-in local dataset endpoints under `/api/v1/local-datasets/*` are strictly restricted to loopback clients (non-loopback `client.host` and `x-forwarded-for` hops return HTTP `403 LOCAL_ACCESS_ONLY`), use SHA-256 allowlisted IDs with symlink/traversal containment, and never leak absolute host paths.

---

## A6 — Plant Disease Neural Knowledge Base (Final)

A6 extends Task 3 with a deep-learning knowledge system beside the legacy classical classifier (legacy behavior is preserved unchanged; the neural feature is **OFF by default**). Three architectures were fully trained on Kaggle (owner-executed) behind one shared interface — feature extractor → 128-d L2 embedding → cosine classifier — and **EfficientNet-B0 was selected on validation Macro-F1 only** (custom CNN 0.995463 and MobileNetV3-Small 0.994891 followed; see Notebook 04 §10–§11 for learning curves and ranking).

| Stage | Result (validation-selected, frozen) |
|---|---|
| Selected model validation (n=4,239) | Accuracy `0.998348667138476`, Macro-F1 `0.9975559409742781`, balanced accuracy `0.9981820531804895` (best epoch 13/15) |
| Calibration | Temperature scaling on validation: T = `0.5408735256274`; NLL `0.080773 → 0.008600`, ECE `0.072065 → 0.001216` |
| Knowledge base | Train-only index: 38,513 cases / 13,039 leaf groups; query retrieves k=5 nearest training cases by cosine similarity |
| Final held-out evaluation (n=11,532, owner-executed) | Classifier accuracy `0.9952306625043358`, Macro-F1 `0.9936481449155976` |
| Frozen policy on held-out | Coverage `0.9980055497745404` (11,509 supported, 23 abstained), selective accuracy `0.9960031279867929`, 46 supported errors; group-aware lower bound `0.9942707648745049` |
| Matched-coverage classifier | Accuracy `0.9962637935528716`, 43 errors on the same 11,509 images |

> **Scientific qualification:** at matched coverage the knowledge policy (46 errors) did **not** demonstrate greater accuracy than the score-only classifier (43 errors). Its contribution is evidence-based reasoning (rules R1–R10), similar-case retrieval, sourced domain facts, Grad-CAM explainability, and abstention with complete diagnostic withholding — not a higher selective accuracy. No field-diagnostic, external-validation, or out-of-distribution claim is made.

**Decision semantics.** `supported` = prediction + 5 similar training cases + sourced facts + reasoning + Grad-CAM (only ever under a verified reviewed policy in the service). `uncertain` = trustworthy inputs but weak evidence — **everything** diagnostic is withheld. `unavailable` = disabled service, invalid artifacts, unreviewed policy, or R1–R6 failure — also fully withheld. Classification, case retrieval, sourced facts, reasoning, and Grad-CAM are separate channels with separate gates; none can substitute for the others.

**Demonstrating the website.** Windows (CMD): `scripts\setup_web.bat` once, stage the genuine artifacts per `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`, then `scripts\run_a6_demo.bat` (neural mode stays OFF unless `set ECOVISION_A6_NEURAL_MODE=true`). Owner-local acceptance with real artifacts passed on Windows/Chrome (disabled-candidate API 7 passed/2 skips; reviewed-copy experimental API 8 passed/1 skip; browser suites passed; see Notebook 04 §22). Full record: `notebooks/04_plant_neural_knowledge_base.ipynb`, `docs/evidence/A6/CP07/handoff.md`.

---

## Models & Held-Out Partition Results

All 15 required supervised ML families were trained with validation-based selection and separate reference baselines.

| Project | Dataset & Verified Split Counts | Evaluated Families (15) | Reference Baseline (separate) | Selected Winner (SHA-256 prefix) | Held-Out Partition Metrics |
|---|---|---|---|---|---|
| **A1 — Air Pollution** | Beijing Multi-Site Air Quality (`286,840 / 61,449 / 61,711`; `410,000` eligible) | Linear Regression, Ridge, Linear SVR, Decision Tree, **Random Forest**, Hist Gradient Boosting (6) | Persistence (1) | **Random Forest** (`50,036,225` B, `28b84ba9...`) | RMSE `20.1194`, MAE `10.1441`, R² `0.952953` |
| **A2 — Forest Cover** | UCI Covertype (`406,708 / 87,152 / 87,152`; `581,012` total) | Logistic Regression, Gaussian NB, LinearSVC, Decision Tree, Random Forest, **HistGradientBoosting** (6) | Majority Baseline (1) | **HistGradientBoosting** (`14,088,049` B, `f208b980...`) | Accuracy `0.946909`, Macro-F1 `0.933206` |
| **A3 — Plant Disease** | PlantVillage `raw/color` (`38,513 / 4,239 / 11,532`; `54,284` eligible) | PCA(256)+LinearSVC, **RandomForestClassifier (1808-d)**, StandardScaler+KNN (3) | None (0) | **RandomForestClassifier** (`90,406,263` B, `fa520eff...`) | Accuracy `0.798647`, Macro-F1 `0.704608` |

---

## Scientific Limitations & Uncertainty Policy

- **`91.78%` Plant Disease Scope Caveat:** On the CP02 PlantVillage validation partition (`n=4,239`) with candidate global threshold `t=0.20`, baseline accuracy is **`80.92%`**. At `t=0.20`, `3,163` samples are accepted (**`74.62%` coverage**) and `1,076` are abstained (**`25.38%` abstention**). The **`91.78%`** accuracy figure (`2,903 / 3,163`, `8.22%` error rate / `260` errors) applies **ONLY** to that `74.62%` accepted subset of the laboratory PlantVillage validation partition — it is **NOT** universal plant disease accuracy, **NOT** guaranteed on accepted samples, and **NOT** field-validated.
- **No Calibrated Probabilities / No Validated OOD Detection:** Displayed scores are raw Random Forest vote fractions (uncalibrated), not calibrated disease probabilities. Out-of-scope crops, non-leaf images, and real-world cluttered field photographs are **NOT** reliably detected as out-of-distribution.
- **Preserved Real Misclassification:** Verified PlantVillage fixture `sample_2` (`Tomato___Tomato_Yellow_Leaf_Curl_Virus`, raw score `0.1225`) is a preserved real misclassification and is never overridden.
- **Abstained Export Guarantee:** When experimental mode abstains, user-facing JSON/CSV exports and local browser history suppress `class_id`, `class_name`, `plant`, `disease`, `is_healthy`, `raw_backend_*`, and `dataset_ground_truth_class` while retaining uncertainty decision metadata, raw numeric score (`confidence_raw`), threshold, `score_status`, and non-diagnostic provenance. The underlying diagnostic REST API response remains unchanged internally.
- **Default Mode & Authorization:** `ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED` defaults to `false`. Enabling it is strictly for bounded qualification testing; production policy activation is **NOT authorized**.
- **Historical Evaluation & Provenance Disclosures:** Full limitations for all three models (mirror provenance, prior test exposure, incomplete physical-leaf identity mappings, Beijing UTC+8 168h requirement, no spatial/block generalization on Covertype) are served via `/api/v1/models/{project}/schema` and shown inside the app's **Methodology** and **Supported Plant Scope & Validation Limitations** panels.

---

## Configuration Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `ECOVISION_HOST` | `127.0.0.1` | Bind host for `scripts/run_web.*` |
| `ECOVISION_PORT` | `8000` | Single-port server port |
| `ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED` | `false` | Opt-in CP02 experimental `t=0.20` abstention mode (`true`/`false`; malformed values fail closed to `false`). **Production activation NOT authorized.** |
| `ECOVISION_IMAGE_UNCERTAINTY_POLICY_PATH` | `docs/evidence/A5/CP02/local_qualification/uncertainty_policy_candidate.json` | Optional override for read-only SHA-256-bound CP02 policy candidate |
| `ECOVISION_ENABLE_LOCAL_DATASET_BROWSER` | `true` | Global kill-switch for loopback-only `/api/v1/local-datasets/*` routes (set `false` to disable all local browsing) |
| `ECOVISION_LOCAL_PLANT_DATASET_DIR` | *(unset / `None`)* | Path to local PlantVillage `raw/color` directory |
| `ECOVISION_LOCAL_AIR_QUALITY_DIR` | *(unset / `None`)* | Path to local Beijing Air Quality raw CSV directory |
| `ECOVISION_LOCAL_FOREST_DATA_PATH` | *(unset / `None`)* | Path to local Covertype `covtype.data` file (or its parent directory) |
| `ECOVISION_FRONTEND_DIST_DIR` | `frontend/dist` | Override compiled SPA build directory |
| `ECOVISION_VERIFY_HASHES_ON_STARTUP` | `true` | SHA-256 + byte-size verification of all 3 models on API startup |
| `ECOVISION_MAX_IMAGE_UPLOAD_BYTES` | `10485760` (10 MiB) | Max image upload size (bounded by inference cap of 64 MiB) |
| `ECOVISION_MAX_JSON_BODY_BYTES` | `1048576` (1 MiB) | Max JSON request payload size |
| `ECOVISION_MAX_CONCURRENT_INFERENCES` | `1` | Concurrency semaphore for Joblib model inference |
| `ECOVISION_INFERENCE_TIMEOUT_SECONDS` | `60.0` | Inference timeout |
| `ECOVISION_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed dev-mode CORS origins |
| `ECOVISION_ENABLE_NEURAL_KNOWLEDGE` | `false` | Opt-in A6 neural knowledge mode (default OFF; the disabled policy candidate still fails closed at R2) |
| `ECOVISION_NEURAL_ARTIFACT_DIR` | *(unset)* | Externally staged selected-model artifact directory (`metadata.json`/`best_model.pt`/`artifact_manifest.json`) |
| `ECOVISION_NEURAL_INDEX_DIR` | *(unset)* | Externally staged train-only case-index directory (`cases.jsonl`/`case_embeddings.npz`/manifest) |
| `ECOVISION_NEURAL_POLICY_PATH` | *(unset)* | Policy file (disabled candidate in repo evidence; sibling `validation_report.json` required for verification). Never commit a reviewed+enabled copy |
| `ECOVISION_A6_NEURAL_MODE` | *(unset)* | Launcher-only opt-in for `scripts\run_a6_demo.bat` (`true` enables neural mode for that launch) |

Playwright acceptance env vars (`frontend/e2e/cp04_acceptance.spec.ts`):
- `PLAYWRIGHT_CHANNEL`: `chrome` or `msedge` (Windows built-in browser; avoids browser downloads)
- `PLAYWRIGHT_BASE_URL`: default `http://127.0.0.1:8000`
- `ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY`: `false` (Mode A) or `true` (Mode B)
- `ECOVISION_REQUIRE_LOCAL_DATASETS`: set `true` to fail if any of the 3 local datasets is unavailable (prevents silent fallback passes)
- `ECOVISION_REQUIRE_ACCEPTED_SAMPLE`: set `true` in Mode B to require `ECOVISION_ACCEPTED_PLANT_SAMPLE`
- `ECOVISION_ACCEPTED_PLANT_SAMPLE`: path to a verified PlantVillage image with raw score `>= 0.20`

---

## Fresh-Clone Setup, Dataset Acquisition & Startup

Prerequisites: **Python 3.11.x** and **Node.js 20 LTS+ / npm 10+**. Windows CMD works without PowerShell.

### Windows — Portable teammate launchers

Install Git for Windows, Python 3.11.x and Node.js 20+ with npm 10+. For a
first-time checkout, download the standalone
[01_Get_EcoVision.bat](scripts/windows/01_Get_EcoVision.bat) (use **Download raw file**)
into a writable parent folder, then double-click it; or clone with CMD:

```cmd
git clone https://github.com/Muhammed-Fathi/EcoVision-ML-Platform.git
cd EcoVision-ML-Platform
```

After cloning, run the scripts in [`scripts/windows/`](scripts/windows/):

| Script | Purpose |
|---|---|
| `01_Get_EcoVision.bat` | Clone or update a clean official `main` checkout by fast-forward only; no reset, stash, clean or push. |
| `02_Setup_EcoVision.bat` | Create/reuse `.venv`, install pinned dependencies, build frontend, check Python packages and verify the existing three model artifacts. |
| `03_Run_Full.bat` | Start full-stack local demo at `http://127.0.0.1:8000/`. |
| `04_Run_Backend.bat` | Start API at port 8000 (`/docs` for Swagger UI). |
| `05_Run_Frontend.bat` | Start Vite at `http://127.0.0.1:5173/` with `/api` proxying to port 8000. |
| `06_Open_Dev_Shell.bat` | Open a project CMD with `.venv` activated; use `code .` for VS Code if installed. |

Normal demo: run `02`, then `03`. For separate frontend development: run `02`,
then `04` and `05` in separate CMD windows. Do not run `03` and `04`
simultaneously (both bind port 8000). Stop servers with Ctrl+C. Re-run setup
after updating. The wrappers detect the checkout relative to their location;
an optional `ECOVISION_PROJECT_DIR` override can point to another checkout.
See [the Windows kit guide](scripts/windows/README.txt) for details.

Raw datasets and retraining are not required for ordinary legacy inference.
Dataset browsing and notebook reproduction may require locally verified data.
A6 neural mode stays OFF by default; authorized local users may explicitly
install optional dependencies with `02_Setup_EcoVision.bat --neural` and
launch `03_Run_Full.bat --neural` after staging genuine external artifacts
per the [A6 runbook](docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md). No launcher
downloads neural weights/index or activates a decision policy.

These wrappers were statically checked; native Windows execution of the new
wrappers is pending. The underlying setup and runtime entry points are unchanged.

### 1. Windows (CMD) — Automated Setup & Startup

```cmd
:: One-time setup: creates .venv, installs Python & npm deps, builds frontend\dist, verifies 3 models
scripts\setup_web.bat

:: Optional: download the 2 SHA-256-pinned PlantVillage fixture images for parity/E2E tests
.venv\Scripts\python.exe scripts\fetch_verified_image_samples.py

:: Launch single-port production server (default: experimental uncertainty DISABLED)
scripts\run_web.bat
```

Open `http://127.0.0.1:8000/` (API docs: `http://127.0.0.1:8000/docs`).

### 2. Manual Setup (Windows CMD or Linux/macOS)

```cmd
:: Windows CMD (replace .venv\Scripts\ with .venv/bin/ on Linux/macOS)
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
cd frontend
npm ci
npm run build
cd ..
```

Linux/macOS launchers: `./scripts/setup_web.sh` and `./scripts/run_web.sh`.

### Optional A6 neural dependencies (explicit neural mode only)

The legacy application above needs **no PyTorch**. Only if you will opt in to neural
mode (`ECOVISION_A6_NEURAL_MODE=true` with `scripts\run_a6_demo.bat`) install the
pinned neural stack into the same venv:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements-neural.txt -c constraints.txt
.venv\Scripts\python.exe -c "import torch, torchvision, numpy, PIL, sklearn; print(torch.__version__)"
```

Then stage the genuine artifacts **outside Git** and verify their SHA-256s before
first launch — see `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md`. Default staged locations
are `models\images_neural\` (selected model), `case_index\` (train-only index), and
`policy_selection\` (disabled candidate + sibling validation report); root-level
`case_index/`, `validation_outputs/`, and `policy_selection/` are git-ignored so they
cannot be committed accidentally. The separately **reviewed policy copy** used for
owner-local experimental acceptance likewise lives outside the repository, is never
committed, and activates nothing in production. The launcher preflights the neural
imports and fails with the install command above if they are missing; it downloads
and installs nothing automatically.

### 3. Optional Full Dataset Acquisition & Verification

Raw datasets are gitignored and never redistributed in Git.

```cmd
.venv\Scripts\python.exe scripts\download_air_quality.py
.venv\Scripts\python.exe scripts\download_forest_cover.py
.venv\Scripts\python.exe scripts\download_plant_disease.py
```

`scripts/download_forest_cover.py` supports both internal (`data/forest_cover`) and external `--data-dir <PATH>` directories, stores portable relative paths (`repo_root` or `data_dir` scope) with zero host absolute paths in `manifest.json`, and reuses existing verified `covtype.data` files without redownloading.

To enable all 3 local dataset browsers at startup (Windows CMD example):

```cmd
set ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=true
set ECOVISION_LOCAL_PLANT_DATASET_DIR=<PATH_TO_PLANTVILLAGE_RAW_COLOR>
set ECOVISION_LOCAL_AIR_QUALITY_DIR=<PATH_TO_AIR_QUALITY_RAW>
set ECOVISION_LOCAL_FOREST_DATA_PATH=<PATH_TO_COVERTYPE_DATA>
set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false
scripts\run_web.bat
```

---

## Automated Testing & Verification

```cmd
:: Python environment, model integrity & full pytest suite
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe scripts\check_environment.py
.venv\Scripts\python.exe -m pytest -ra
.venv\Scripts\python.exe scripts\verify_system.py --require-images

:: Frontend checks
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
npm run test:e2e:list
```

*(Expected skips when raw datasets are not inside `data/`: 17 raw-data pytest checks — 8 Covertype + 9 Beijing Air Quality.)*

### Real-Browser Playwright Acceptance (Run on Windows CMD)

See `docs/evidence/A5/A5_2/WINDOWS_REMAINING_ACCEPTANCE.md` for the authoritative Mode A and Mode B commands (superseding `docs/evidence/A5/A5_1/WINDOWS_REMAINING_ACCEPTANCE.md`, which referenced an outdated env var name).

- **Mode A** (`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false`, `ECOVISION_REQUIRE_LOCAL_DATASETS=true`): runs `npm run test:e2e` across both `ecovision.spec.ts` (6 tests) and `cp04_acceptance.spec.ts` (3 active + 1 Mode B skip).
- **Mode B** (`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=true`, `ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=true`, `ECOVISION_REQUIRE_LOCAL_DATASETS=true`, `ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true`, `ECOVISION_ACCEPTED_PLANT_SAMPLE=<PATH>`): runs `npx playwright test e2e/cp04_acceptance.spec.ts` (4 active, 0 skipped). Return the server to Mode A afterwards.

---

## Dataset Citations, Attribution & Redistribution

No raw datasets are committed to or redistributed by this repository. See `data/DATA_SOURCES.md` and `docs/evidence/A5/A5_2/LICENSING_AND_REDISTRIBUTION.md` for full details.

| Project | Dataset | Source / DOI | Declared License | Raw Payload in Git? |
|---|---|---|---|---|
| **A1** | Beijing Multi-Site Air-Quality Data (UCI ID 501) — S. Chen (2019); Zhang et al. (2017), *Proc. R. Soc. A* 473(2205) | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data · DOI `10.24432/C5RK5G` | **CC BY 4.0** | No |
| **A2** | Covertype (UCI ID 31) | https://archive.ics.uci.edu/dataset/31/covertype · DOI `10.24432/C50K5N` | **CC BY 4.0** | No |
| **A3** | PlantVillage (`raw/color`) — Mohanty, Hughes & Salathé (2016), *Front. Plant Sci.* 7:1419 | https://huggingface.co/datasets/mohanty/PlantVillage · DOI `10.3389/fpls.2016.01419` | **CC BY-SA 3.0** (declared on HF dataset card; no `LICENSE` file in GitHub author repo) | No |

- **Model artifact redistribution & software license:** Public access to raw datasets does not automatically establish unrestricted redistribution rights for trained PlantVillage-derived model weights (`models/images/best_model.joblib`). The public baseline `LICENSE` and `THIRD_PARTY_NOTICES.md` are preserved byte-for-byte by CP07-R1 and no new license is selected; artifact/pretrained-weight redistribution decisions remain unresolved owner decisions prior to any public release (see `docs/evidence/A6/CP07/clean_export_manifest.md` §9).
- **Known dependency advisories:** `npm audit --omit=dev` (2026-12-15) reports 2 transitive advisories (`react-router` high, `react-router-dom` moderate) whose automatic fix requires a breaking upgrade to `react-router-dom@7.18.7`. EcoVision uses client-side static routing only (no SSR/action endpoints); evaluate before any non-local deployment.

---

## Documentation & Evidence

- `docs/PROJECT_REQUIREMENTS.md` · `docs/ENGINEERING_PLAN.md` · `docs/INTERFACE_CONTRACT.md` · `docs/ACCEPTANCE_CRITERIA.md`
- `docs/WEB_ARCHITECTURE.md` · `docs/API_CONTRACT.md` · `docs/ENVIRONMENT.md`
- `docs/evidence/A0/` .. `docs/evidence/A4/` — foundation, ML, web app, and UX evidence (includes runtime-referenced `A4/CP01/direct_inference_parity.json`)
- `docs/evidence/A5/CP01/` .. `docs/evidence/A5/CP04/` — uncertainty qualification (includes SHA-256-bound `CP02/local_qualification/`), CP03 UI/API, and CP04 local dataset testing
- `docs/evidence/A5/A5_1/` — preserved immutable prior acceptance snapshot
- `docs/evidence/A5/A5_2/` — **authoritative release-readiness closure**, superseding Windows runbook, licensing review, dependency-complete release manifest, and isolated export validation log
- `docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md` — owner-local import of the genuine externally staged A6 artifacts + safe demo launch
- `docs/evidence/A6/CP07/` — CP07 final closeout: verified aggregate evidence, clean-export manifest/allowlist, and final handoff
- `docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md` · `docs/A6_WINDOWS_CMD_TRAINING_RUNBOOK.md` · `docs/A6_NEURAL_KNOWLEDGE_CONTRACT.md` — A6 evaluation/training runbooks and contract
