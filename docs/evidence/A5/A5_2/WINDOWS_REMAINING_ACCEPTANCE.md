# EcoVision A5.2 — Authoritative Windows Acceptance Procedure (Supersedes A5.1)

> **Superseding Correction Notice:** This runbook **supersedes** `docs/evidence/A5/A5_1/WINDOWS_REMAINING_ACCEPTANCE.md` (which is preserved unmodified as immutable historical evidence).
> - **Corrected env var:** `ECOVISION_ENABLE_EXPERIMENTAL_IMAGE_UNCERTAINTY` (incorrect in A5.1) → **`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED`** (actual backend setting at `backend/config.py:364`).
> - **Hardened checks:** Configured acceptance runs now set **`ECOVISION_REQUIRE_LOCAL_DATASETS=true`** so missing datasets fail loudly instead of silently passing fallback branches, and Mode B sets **`ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true`** so claiming full Mode B acceptance requires a verified accepted image (`raw score >= 0.20`).
> - **Status:** Real-browser Playwright runtime remains **`NOT_RUN` in the Linux sandbox** (no browser binary installed). Owner previously reported `ecovision.spec.ts` `6 passed (49.7s)` on Windows Chrome at `2707dc30...`; execution of `cp04_acceptance.spec.ts` in both modes below has **not** yet been run on Windows.

## Prerequisites (Windows CMD)

1. Pull the latest A5.2 commit on `arena/cf720020-ecovision-ml-platform-dev` and verify clean working tree (leave local untracked `experiment_air_history.csv` untouched and excluded from Git).
2. Rebuild frontend production bundle:
   ```cmd
   cd frontend
   npm ci
   npm run build
   cd ..
   ```
3. Ensure the 2 SHA-256-pinned PlantVillage fixture images are present:
   ```cmd
   .venv\Scripts\python.exe scripts\fetch_verified_image_samples.py
   ```
4. Prepare verified paths to all 3 local datasets (replace `<...>` placeholders with your local directories).

## Mode A — Default Server (`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false`)

**Terminal 1 (Server — Mode A, all 3 local datasets enabled):**
```cmd
set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false
set ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=true
set ECOVISION_LOCAL_PLANT_DATASET_DIR=<PATH_TO_PLANTVILLAGE_RAW_COLOR>
set ECOVISION_LOCAL_AIR_QUALITY_DIR=<PATH_TO_AIR_QUALITY_RAW>
set ECOVISION_LOCAL_FOREST_DATA_PATH=<PATH_TO_COVERTYPE_DATA>
scripts\run_web.bat
```

**Terminal 2 (Playwright — full 10-test suite, all 3 datasets required; expects `9 passed, 1 skipped`):**
```cmd
cd frontend
set PLAYWRIGHT_CHANNEL=chrome
set ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=false
set ECOVISION_REQUIRE_LOCAL_DATASETS=true
npm run test:e2e
```

**Optional Mode A unconfigured-fallback check (separate restart with local browser disabled; expects `3 passed, 1 skipped`):**
```cmd
:: Terminal 1: set ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=false && scripts\run_web.bat
cd frontend
set PLAYWRIGHT_CHANNEL=chrome
set ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=false
set ECOVISION_REQUIRE_LOCAL_DATASETS=false
npx playwright test e2e/cp04_acceptance.spec.ts
```

## Mode B — Experimental Uncertainty (`t=0.20`, Qualification Only)

Stop Terminal 1 (`Ctrl+C`), then restart with **`ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=true`** (production activation remains **NOT authorized**):

**Terminal 1 (Server — Mode B, all 3 local datasets enabled):**
```cmd
set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=true
set ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=true
set ECOVISION_LOCAL_PLANT_DATASET_DIR=<PATH_TO_PLANTVILLAGE_RAW_COLOR>
set ECOVISION_LOCAL_AIR_QUALITY_DIR=<PATH_TO_AIR_QUALITY_RAW>
set ECOVISION_LOCAL_FOREST_DATA_PATH=<PATH_TO_COVERTYPE_DATA>
scripts\run_web.bat
```

**Terminal 2 (Playwright — requires all 3 local datasets AND a verified accepted image `>= 0.20`; expects `4 passed, 0 skipped`):**
```cmd
cd frontend
set PLAYWRIGHT_CHANNEL=chrome
set ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=true
set ECOVISION_REQUIRE_LOCAL_DATASETS=true
set ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true
set ECOVISION_ACCEPTED_PLANT_SAMPLE=<PATH_TO_VERIFIED_ACCEPTED_PLANTVILLAGE_IMAGE_GE_0.20>
npx playwright test e2e/cp04_acceptance.spec.ts
```

## Mandatory Post-Test Reset & Report-Back Checklist

1. Stop Terminal 1 and reset to default: `set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false`.
2. Report back:
   - Exact `git rev-parse HEAD`
   - Mode A configured output (`9 passed, 1 skipped` expected, duration)
   - Mode A unconfigured output if run (`3 passed, 1 skipped` expected)
   - Mode B output (`4 passed, 0 skipped` expected, duration, confirming abstained JSON/CSV omits all predicted and `raw_backend_*` keys)
   - Zero console/page/HTTP errors and zero host-path leaks
   - Confirmation `experiment_air_history.csv` remains excluded and untouched
