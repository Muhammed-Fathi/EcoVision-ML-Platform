# EcoVision REST API Contract (`/api/v1`)

Machine-readable schema: `GET /openapi.json`  
Interactive Swagger UI: `GET /docs`  
Backend version: `1.0.0`  
Canonical project identifiers: **`regression`**, **`classification`**, **`images`**.

## 1. Error Envelope

Every non-2xx response (including FastAPI/Pydantic validation failures, body-limit rejections, and
unhandled errors) returns a structured JSON envelope with no stack traces or internal secrets:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request payload failed schema validation.",
    "details": []
  }
}
```

| HTTP Status | Typical `error.code` | Meaning |
| --- | --- | --- |
| `400` | `INVALID_ASSET_NAME`, `INVALID_CONTENT_LENGTH`, `BAD_REQUEST` | Invalid/traversal asset name or malformed/negative/conflicting `Content-Length`. |
| `404` | `UNKNOWN_PROJECT`, `ASSET_NOT_FOUND`, `RESULTS_UNAVAILABLE`, `NOT_FOUND` | Unknown project ID, missing allowlisted asset/results, or unknown route. |
| `413` | `PAYLOAD_TOO_LARGE` | Request body byte budget, image upload limit, pixel count, or decompression guard exceeded. |
| `415` | `UNSUPPORTED_MEDIA_TYPE` | Unsupported upload MIME type or image file format. |
| `422` | `VALIDATION_ERROR`, `INVALID_INPUT`, `INVALID_TIMESTAMP`, `INVALID_CATEGORICAL_CHOICE`, `EMPTY_UPLOAD`, `CORRUPT_IMAGE` | Domain/schema/image decode failure. |
| `500` | `INTERNAL_ERROR` | Unexpected server failure (details withheld). |
| `503` | `ARTIFACT_UNAVAILABLE`, `ARTIFACT_INTEGRITY_ERROR`, `SERVICE_BUSY` | Missing/corrupt/invalid artifact or inference concurrency timeout. |

## 2. Request Body & Concurrency Limits (Pure ASGI Guard)

`RequestBodyLimitMiddleware` in `backend/main.py` enforces hard byte budgets directly on the ASGI
`receive` stream **before** JSON or multipart parsing/spooling — protecting the server even when
`Content-Length` is omitted (chunked transfer encoding) or under-reports the real payload size.
Oversized requests return HTTP `413 PAYLOAD_TOO_LARGE` and never reach model inference.

| Endpoint | Default Max Body Limit | Env Override |
| --- | --- | --- |
| `POST /api/v1/predict/images` | `10 MiB` image (`ECOVISION_MAX_IMAGE_UPLOAD_BYTES`, capped at `64 MiB`) + `1 MiB` multipart overhead (`ECOVISION_MULTIPART_OVERHEAD_BYTES`) = **`11 MiB` total** | Both vars above |
| `POST /api/v1/predict/regression` | **`1 MiB` JSON** (~90× a real 168-hour A1 demo payload of ~11.5 KB) | `ECOVISION_MAX_JSON_BODY_BYTES` |
| `POST /api/v1/predict/classification` | **`1 MiB` JSON** | `ECOVISION_MAX_JSON_BODY_BYTES` |

Image validation (`validate_image_bytes`) and all model inference calls run inside worker threads
via `anyio.to_thread.run_sync`, keeping the async event loop responsive. Heavy inference calls are
bounded by `threading.BoundedSemaphore(ECOVISION_MAX_CONCURRENT_INFERENCES)` (default `1`, timeout
`ECOVISION_INFERENCE_TIMEOUT_SECONDS=60.0`).

## 3. Meta & Health Endpoints

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/` | Service index returning `service`, `version`, `api_prefix`, `docs_url`, `openapi_url`, `health_live`, `health_ready`. | `200` |
| `GET` | `/api/v1/health/live` | Process liveness probe; **independent of model artifact readiness**. | `200` |
| `GET` | `/api/v1/health/ready` | Artifact readiness probe reflecting real file existence, byte size, streaming SHA-256 digest, and metadata validity for all 3 projects. | `200` (all ready), `503` (any not ready) |

## 4. Model Reporting Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/models` | Lists all 3 projects with `total_required_model_families: 15`, `total_evaluated_model_families: 15`, artifact readiness status, and selected model labels. |
| `GET` | `/api/v1/models/{project}` | Full artifact metadata summary, SHA-256/size verification, A1 `training_source_revision` provenance note, allowlisted figure links, and scientific limitations. |
| `GET` | `/api/v1/models/{project}/schema` | Input/output schemas, feature descriptions, valid choices, observed ranges, API upload limits, and class ordering (`model.classes_`). |
| `GET` | `/api/v1/models/{project}/metrics` | Separate `validation` and `test` metrics read directly from committed metadata/results, plus `cross_check` against `model_comparison.csv`, A1 full vs matched test populations, and limitations. |
| `GET` | `/api/v1/models/{project}/comparison` | All evaluated model families (`6` regression, `6` classification, `3` images) separated cleanly from `reference_baselines` (A1 persistence, A2 majority baseline). |

## 5. Dataset Reporting & Figure Asset Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/datasets` | Lists all 3 datasets with split totals, source/license summaries, and limitation counts. |
| `GET` | `/api/v1/datasets/{project}` | Dataset metadata, sanitized manifest summary (for `images`, strips the 54,305-row `inventory` array and reports `inventory_omitted_count: 54305`), counts, allowlisted figures, and scientific limitations. |
| `GET` | `/api/v1/datasets/{project}/quality` | Committed `data_quality.json` report (record counts before/after, missingness, duplicate/leakage checks). |
| `GET` | `/api/v1/datasets/{project}/splits` | Committed `split_summary.json` (plus A3 `grouping_audit_summary` documenting `1,344` unverified non-singleton images, `8,869` singleton images, and `2` ambiguous cross-class `Tomato___Late_blight` candidates). |
| `GET` | `/api/v1/datasets/{project}/examples` | Committed demo examples (A1: 4 historical reference sequences joined with `reference_prediction_ug_m3` and `observed_pm25_next_hour_ug_m3` from `parity_predictions.json`; A2: 3 tabular records; A3: 2 metadata records with `image_available_locally: false`). |
| `GET` | `/api/v1/datasets/{project}/figures/{asset_name}` | Serves allowlisted top-level `*.png` figures from `results/{project}/figures/` (`image/png`, `X-Content-Type-Options: nosniff`). Rejects traversal, hidden files, non-PNG files, and escaping symlinks. |

## 6. Prediction Endpoints

### `POST /api/v1/predict/regression`
- **Nature of data:** **Historical reference forecasting** trained on Beijing Multi-Site Air Quality records (2013–2017). **Not a live environmental monitoring feed.**
- **Content-Type:** `application/json` (max `1 MiB`)
- **Current issuance record (`RegressionPredictRequest`, `extra="forbid"`):**
  - `station` (required): exact spelling of one of the 12 Beijing monitoring sites:
    `Aotizhongxin`, `Changping`, `Dingling`, `Dongsi`, `Guanyuan`, `Gucheng`, `Huairou`,
    **`Nongzhanguan`**, `Shunyi`, `Tiantan`, `Wanliu`, `Wanshouxigong`.
  - `timestamp` (required string): top-of-the-hour issuance time `t` in Beijing local time (`Asia/Shanghai (UTC+8)`), formatted `'YYYY-MM-DD HH:MM:SS'` or ISO-8601 (timezone-aware offsets converted to UTC+8). Target is PM2.5 at `t + 1 hour`.
  - Pollutant & meteorological fields at issuance time `t` (all required keys, nullable explicit `null` when missing; booleans and non-finite floats rejected with `422`):
    `pm25`, `pm10`, `so2`, `no2`, `co`, `o3`, `temp`, `pres`, `dewp`, `rain`, `wspm`, `wd` (16 compass directions `N, NNE, NE, ENE, E, ESE, SE, SSE, S, SSW, SW, WSW, W, WNW, NW, NNW` or `null`).
  - `history` (required list of **exactly 168 consecutive hourly records**, oldest first, ending at `t - 1h`):
    - **Each `RegressionHistoryItem` (`extra="forbid"`) contains exactly three fields:**
      - `timestamp` (`str`): hourly Beijing local time (or ISO-8601 converted to UTC+8)
      - `pm25` (`float | null`): observed PM2.5 (`ug/m^3`) or explicit `null`
      - `pm10` (`float | null`): observed PM10 (`ug/m^3`) or explicit `null`
    - The remaining pollutant and weather fields (`so2`, `no2`, `co`, `o3`, `temp`, `pres`, `dewp`, `rain`, `wd`, `wspm`) belong **only** to the top-level current issuance record, **not** inside `history` items.
    - Future observations, gaps, duplicates, or fabricated/interpolated hours are rejected (`422`).
- **Response (`RegressionPredictResponse`, `200`):**
  `project` (`"regression"`), `model_name`, `station`, `issuance_timestamp`, `forecast_timestamp`,
  `timezone` (`"Asia/Shanghai (UTC+8)"`), `horizon_hours` (`1`), `prediction` (`float`),
  `predictions` (`list[float]`), `units` (`"ug/m^3"`), `n` (`1`), `history_hours_used` (`168`),
  `artifact_sha256`, `elapsed_ms`, `timing_note`.

### `POST /api/v1/predict/classification`
- **Content-Type:** `application/json` (max `1 MiB`)
- **Input (`ClassificationPredictRequest`, `extra="forbid"`):** 10 finite continuous geographical features (`Elevation`, `Aspect`, `Slope`, `Horizontal_Distance_To_Hydrology`, `Vertical_Distance_To_Hydrology`, `Horizontal_Distance_To_Roadways`, `Hillshade_9am`, `Hillshade_Noon`, `Hillshade_3pm`, `Horizontal_Distance_To_Fire_Points`) plus `Wilderness_Area` (`int 1..4` or documented name) and `Soil_Type` (`int 1..40` or documented name). Booleans rejected. Encoded to 54 features exclusively by `src.classification.features.encode_user_record`.
- **Response (`ClassificationPredictResponse`, `200`):**
  `project` (`"classification"`), `model_name`, `predicted_class_id` (`int | null`), `predicted_label`,
  `predictions` (`list[str]`), `n` (`1`), `probabilities` (`dict[str, float] | null`, aligned to
  `model.classes_`), `probabilities_note`, `validation` (`encoding_used`, `encoder`,
  `encoded_feature_count`, `continuous_ranges_source`, `wilderness_area_id`, `wilderness_area_name`,
  `soil_type_id`, `soil_type_name`), `artifact_sha256`, `elapsed_ms`, `timing_note`.

### `POST /api/v1/predict/images`
- **Content-Type:** `multipart/form-data` with field name **`file`** (max `11 MiB` total body budget; max `10 MiB` image bytes; max `40,000,000` pixels; allowed formats `JPEG`, `PNG`, `WEBP`, `BMP`, `TIFF`). Client-supplied server paths are never accepted.
- **Response (`ImagePredictResponse`, `200`):**
  `project` (`"images"`), `model_name`, `prediction` (`class_id`, `class_name`, `label`, `plant`,
  `disease`, `is_healthy`, nullable `confidence`), `predictions`, `n` (`1`),
  `image_info` (`format`, `width`, `height`, `size_bytes`),
  `preprocessing` (`image_size`, `color_mode`, `feature_extraction`, `feature_dimension`),
  `confidence_note` (decision scores never converted to probabilities; not calibrated certainty),
  `field_limitation` (laboratory PlantVillage only; not validated for field photography),
  `artifact_sha256`, `elapsed_ms`, `timing_note`.

## 7. Portable Verified Image Fixture Workflow (Testing Only)

Raw PlantVillage images are NOT redistributed in Git or served by the API. Integration tests in
`tests/backend/test_inference_endpoints.py` resolve the two pinned, SHA-256-verified samples via
`tests/backend/image_fixtures.py` in this order:
1. `data/plant_disease/plantvillage/raw/color/<relative_path>`
2. `ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR` (`<dir>/<relative_path>` or `<dir>/<filename>`)
3. `data/plant_disease/verified_samples/<relative_path>` (gitignored)

Acquire only those two pinned samples (revision `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`):
```bash
python scripts/fetch_verified_image_samples.py
```
Set `ECOVISION_REQUIRE_IMAGE_FIXTURES=1` during qualification runs to fail loudly (instead of
skipping) when verified samples are missing or corrupted.

## 8. Documented Scientific Qualifications Surfaced by the API

1. **A1 (`regression`):** Historical reference records only (2013–2017, not live monitoring); prior test exposure; mirror authenticity unverified (CC BY 4.0); `models/regression/metadata.json` records `training_source_revision=202171f7af48fa2db262b103b079ffec9bf576d6` alongside `trained_at=2026-12-14T18:48:00.543663+00:00` / R1 commit `6363bcdb` (preserved unmodified).
2. **A2 (`classification`):** No spatial generalization guarantee; prior smoke-run exposure; 4-decimal CSV precision rounding on `val_macro_precision` and `val_macro_recall`; probabilities not calibrated certainty.
3. **A3 (`images`):** Laboratory PlantVillage only (not independently validated for field conditions); CP03/R1 exposure; inferred leaf groups leave `1,344` unverified non-singleton images, `8,869` singleton images, and `2` ambiguous `Tomato___Late_blight` candidates; uncalibrated probabilities / nullable confidence.
