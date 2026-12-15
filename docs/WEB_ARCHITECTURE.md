# EcoVision Web Application Architecture (A4-CP01)

## 1. Architecture Decision

Streamlit was **explicitly rejected** by the repository owner as the final web UI framework.
Following owner approval, Phase A4 migrates EcoVision from the A0 Streamlit placeholder to a decoupled, production-style full-stack architecture:

- **Backend (implemented in A4-CP01):** Python 3.11.x + **FastAPI 0.115.6** + **Uvicorn 0.34.0** + **Pydantic 2.10.4** + **Starlette 0.41.3** serving a versioned REST API under `/api/v1` backed directly by the accepted scikit-learn/Joblib model artifacts and protected `src.<project>.inference.predict` contracts.
- **Frontend (planned for subsequent A4 checkpoints — NOT implemented in A4-CP01):** Responsive English-language **React + Vite + TypeScript + Tailwind CSS + Recharts** single-page application in `frontend/`.
  - During local development, Vite proxies `/api` requests to the FastAPI server (`http://127.0.0.1:8000`) so browser code uses relative `/api/v1/...` URLs without hard-coding backend hosts.
  - For integrated local production serving (later checkpoint), FastAPI can serve the built static bundle from `frontend/dist/` alongside `/api/v1/...` from a single Uvicorn process.
- **Out of scope unless separately authorized:** database/ORM, authentication/accounts, external third-party prediction APIs, cloud deployment, React UI implementation, and Streamlit fallback UI.

```text
Browser (Future A4 Frontend Checkpoint)
  React + Vite + TypeScript + Tailwind CSS + Recharts
        │
        │  HTTP JSON / multipart/form-data (/api/v1/*)
        │  (Vite dev proxy in dev; static bundle served by FastAPI in later prod CP)
        ▼
FastAPI + Uvicorn Backend  (backend/)
  ├── Middleware: CORS allowlist, Content-Length pre-check, X-Content-Type-Options: nosniff
  ├── Routers:    health, models, datasets, regression, classification, images
  ├── Schemas:    Pydantic v2 request/response & structured ApiError envelope
  └── Services:
        ├── ArtifactRegistry  (read-only startup SHA-256/size/metadata verification; no joblib.load)
        ├── PredictionService (BoundedSemaphore, upload bounds, delegates to src.*.inference)
        ├── ResultsService    (reads results/* CSV/JSON, strips 8.8 MB inventory, allowlisted PNGs)
        └── ExamplesService   (demo payloads joined with parity references)
        │
        │  Direct Python calls (no caching, no monkeypatching, no reimplemented preprocessing)
        ▼
Protected Accepted ML Layer (A1 / A2 / A3)
  ├── src/regression/inference.py     ──▶ models/regression/best_model.joblib (50.0 MB)
  ├── src/classification/inference.py ──▶ models/classification/best_model.joblib (14.1 MB)
  ├── src/images/inference.py         ──▶ models/images/best_model.joblib (90.4 MB)
  └── results/{regression,classification,images}/  +  data/*/manifest.json
```

## 2. Backend Package Layout

| Path | Responsibility |
| --- | --- |
| `backend/__init__.py` | Package version (`1.0.0`). |
| `backend/config.py` | Repo-root path resolution, `PROJECT_SPECS` (canonical IDs `regression`, `classification`, `images`, expected SHA-256/sizes, required 15 model families), `SCIENTIFIC_LIMITATIONS`, and `Settings.from_env()`. |
| `backend/main.py` | `create_app(settings=None)` factory, module-level `app`, FastAPI lifespan initializing read-only `ArtifactRegistry`, CORS, `Content-Length` guard, `nosniff` header, structured error handlers, `GET /` index, Swagger `/docs`, and OpenAPI `/openapi.json`. |
| `backend/schemas/` | `common.py` (`ErrorResponse`, `ApiError` subclasses, health/model/dataset models), `regression.py` (A1 strict 168-hour contract), `classification.py` (A2 10 continuous + 1 wilderness + 1 soil contract), `images.py` (A3 multipart result with nullable `confidence`). |
| `backend/services/artifacts.py` | Read-only artifact registry with streaming 1 MiB SHA-256 verification, `(size, mtime_ns)` change detection before inference, metadata validation via protected `src.<project>.inference._validate_metadata`, and zero startup downloads/training/deserialization. |
| `backend/services/predictions.py` | Bounded concurrency (`threading.BoundedSemaphore`, default `1`), off-event-loop execution via `anyio.to_thread.run_sync`, bounded 64 KiB chunked image upload read, Pillow `DecompressionBombWarning`-as-error + pixel/format/full-decode checks, direct pass-through to `src.<project>.inference.predict`. |
| `backend/services/results.py` | Loads committed `results/*` CSV/JSON and `data/*/manifest.json` (strips 54,305-row `inventory` from `plant_disease/manifest.json`, reducing 8.8 MB to ~14 KB), separates A1 persistence and A2 majority baselines from the 15 required model families, cross-checks metadata vs CSV metrics (preserving A2 4-decimal CSV precision note), and resolves allowlisted `*.png` figures with symlink-escape and path-traversal rejection. |
| `backend/services/examples.py` | Serves A1 demo sequences (joined with `parity_predictions.json`), A2 metadata examples, and A3 `demo_examples.json` metadata (explicitly marking `image_available_locally: false`). |
| `backend/routers/` | Thin FastAPI routers for `health`, `models`, `datasets`, `regression`, `classification`, and `images`. |

## 3. Artifact Integrity, Caching, and Concurrency Policy

1. **Read-only preservation:** The backend never trains, tunes, downloads, recompresses, or modifies any file under `models/`, `results/`, `notebooks/`, `src/{regression,classification,images}/`, `data/`, or `docs/evidence/{A0,A1,A2,A3}/`.
2. **Startup verification (without deserialization):** Lifespan initializes `ArtifactRegistry`, checking existence, byte size, streaming SHA-256 digest, and schema metadata via each project's `_validate_metadata`. It does **not** run `joblib.load` at startup.
3. **Pre-inference drift check:** Before every prediction, `require_ready(project)` verifies file presence and `(size, mtime_ns)`. If a file changed on disk after startup, its SHA-256 digest is recomputed and mismatched/missing/invalid artifacts fail closed with HTTP `503`.
4. **No silent model caching in A4-CP01:** Accepted `src.<project>.inference.predict()` functions call `joblib.load()` on each request. Per A4-CP01 rules, the backend does **not** monkeypatch, bypass, or silently cache accepted inference modules. Measured Linux timings (see `docs/evidence/A4/CP01/inference_timings.json`):
   - `regression` (50.0 MB): cold `joblib.load` `1743.69 ms`, reload `947.22 ms`, `src.predict` `1025.68–1032.99 ms`.
   - `classification` (14.1 MB): cold `joblib.load` `346.37 ms`, reload `371.17 ms`, `src.predict` `369.70–376.04 ms`.
   - `images` (90.4 MB): cold `joblib.load` `3474.84 ms`, reload `3252.26 ms`, `src.predict` `3423.33–3583.65 ms`.
   Any future explicit model-caching optimization must be benchmarked, verified for parity, and approved separately (since caching requires invoking the estimator without mutating `src/*/inference.py` or changing accepted contract behavior).
5. **Concurrency bounding:** Prediction endpoints serialize CPU- and memory-heavy Joblib loads behind a `BoundedSemaphore(max_concurrent_inferences)` (default `1`, configurable via `ECOVISION_MAX_CONCURRENT_INFERENCES`), preventing concurrent 90 MB Random Forest loads from exhausting sandbox/laptop RAM. Saturated requests wait up to `ECOVISION_INFERENCE_TIMEOUT_SECONDS` (default `60.0 s`) and otherwise return structured HTTP `503 SERVICE_BUSY`.

## 4. Security Controls

- **CORS:** Explicit origin allowlist via `ECOVISION_CORS_ORIGINS` (defaults to `http://localhost:5173,http://127.0.0.1:5173`), `allow_credentials=False`, methods `GET/POST/OPTIONS`, headers `Content-Type/Accept`.
- **No arbitrary deserialization or server paths:** Model paths come exclusively from server-side `PROJECT_SPECS`; client-supplied paths are never accepted.
- **Request-body & image upload defense-in-depth:** Pure ASGI `RequestBodyLimitMiddleware` enforces streaming byte budgets before JSON or multipart parsing/spooling even when `Content-Length` is omitted or under-reported (`11 MiB` total for multipart images = `10 MiB` image + `1 MiB` overhead; `1 MiB` JSON for regression/classification; malformed/negative/conflicting `Content-Length` rejected with `400`). Individual upload reads enforce `max_image_upload_bytes` in 64 KiB chunks (`<= 64 MiB` inference limit), MIME check, Pillow `DecompressionBombWarning` promoted to exception, explicit pixel ceiling (`40,000,000` pixels), allowlisted formats (`JPEG`, `PNG`, `WEBP`, `BMP`, `TIFF`), full `img.load()` decode validation offloaded to a worker thread via `anyio.to_thread.run_sync`, and forwarding of original raw bytes directly to `src.images.inference.predict()`.
- **Allowlisted figure assets:** Only top-level non-hidden `*.png` regular files inside `results/<project>/figures/` that resolve strictly within `figures_dir` (blocking `..`, separators, URL-encoded traversal, dotfiles, non-PNG files, and symlinks escaping the directory). `X-Content-Type-Options: nosniff` is set on all responses.
- **Structured errors without stack traces:** All error responses use `{"error": {"code": ..., "message": ..., "details": ...}}`. Unhandled exceptions log server-side and return generic HTTP `500 INTERNAL_ERROR`.

## 5. Configuration Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `ECOVISION_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed browser origins. |
| `ECOVISION_MAX_IMAGE_UPLOAD_BYTES` | `10485760` (10 MiB) | Maximum accepted image upload byte size (must be `<= 64 MiB`). |
| `ECOVISION_MAX_IMAGE_PIXELS` | `40000000` | Maximum decoded pixel count (`width * height`). |
| `ECOVISION_MAX_CONCURRENT_INFERENCES` | `1` | `BoundedSemaphore` width for simultaneous predictions. |
| `ECOVISION_INFERENCE_TIMEOUT_SECONDS` | `60.0` | Timeout acquiring the inference concurrency slot. |
| `ECOVISION_VERIFY_HASHES_ON_STARTUP` | `true` | Toggle streaming SHA-256 verification on startup. |

## 6. Cross-Platform Startup Commands

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Windows CMD (documented; execution on Windows pending in A4-CP01)
```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt -c constraints.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`, and the machine-readable schema at `http://127.0.0.1:8000/openapi.json`.
