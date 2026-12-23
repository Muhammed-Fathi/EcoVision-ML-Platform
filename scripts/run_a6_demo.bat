@echo off
setlocal

REM EcoVision A6 Local Demo Launcher (Windows CMD - no PowerShell required)
REM
REM Purpose: start the single-port EcoVision web app (compiled frontend + API)
REM locally, optionally with the A6 Neural Knowledge workspace enabled.
REM
REM Safety guarantees:
REM   - Neural knowledge mode is OFF unless explicitly opted in for this launch
REM     (set ECOVISION_A6_NEURAL_MODE=true). The deployed default stays OFF.
REM   - Localhost-only: ECOVISION_HOST must be 127.0.0.1, localhost, or ::1.
REM   - This launcher NEVER trains, downloads artifacts, publishes anything,
REM     or activates a policy. It only verifies staged files exist, then starts
REM     the server. Artifact integrity (SHA-256) is verified by the backend.
REM   - The configured policy candidate remains disabled/unreviewed unless a
REM     separately verified reviewed policy file is configured; the launcher
REM     itself activates nothing.
REM
REM Configurable environment (defaults shown):
REM   ECOVISION_HOST=127.0.0.1            ECOVISION_PORT=8000
REM   ECOVISION_A6_NEURAL_MODE=(unset)    set true to opt in for this launch
REM   ECOVISION_NEURAL_ARTIFACT_DIR=%REPO%\models\images_neural
REM   ECOVISION_NEURAL_INDEX_DIR=%REPO%\case_index
REM   ECOVISION_NEURAL_POLICY_PATH=%REPO%\policy_selection\policy_candidate.json
REM   ECOVISION_LOCAL_PLANT_DATASET_DIR  (optional; enables local case thumbnails)
REM See docs\A6_CP07_LOCAL_IMPORT_RUNBOOK.md for staging the genuine artifacts.

cd /d "%~dp0\.."

if not defined ECOVISION_HOST set "ECOVISION_HOST=127.0.0.1"
if not defined ECOVISION_PORT set "ECOVISION_PORT=8000"

if /i "%ECOVISION_HOST%"=="127.0.0.1" goto :host_ok
if /i "%ECOVISION_HOST%"=="localhost" goto :host_ok
if /i "%ECOVISION_HOST%"=="::1" goto :host_ok
echo [ERROR] Refusing non-localhost bind host "%ECOVISION_HOST%".
echo This demo launcher is localhost-only. Unset ECOVISION_HOST to use 127.0.0.1.
exit /b 1
:host_ok

REM Explicit per-launch opt-in (CP07-R1): neural mode is forced OFF unless
REM ECOVISION_A6_NEURAL_MODE=true for THIS launch. An inherited
REM ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true can never bypass this opt-in.
set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false"
if /i "%ECOVISION_A6_NEURAL_MODE%"=="true" set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true"

if /i not "%ECOVISION_ENABLE_NEURAL_KNOWLEDGE%"=="true" goto :checks
REM Neural opt-in defaults: externally staged genuine artifacts beside the repo.
if not defined ECOVISION_NEURAL_ARTIFACT_DIR set "ECOVISION_NEURAL_ARTIFACT_DIR=%CD%\models\images_neural"
if not defined ECOVISION_NEURAL_INDEX_DIR set "ECOVISION_NEURAL_INDEX_DIR=%CD%\case_index"
if not defined ECOVISION_NEURAL_POLICY_PATH set "ECOVISION_NEURAL_POLICY_PATH=%CD%\policy_selection\policy_candidate.json"
:checks

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment missing: .venv\Scripts\python.exe
  echo Run scripts\setup_web.bat first ^(creates .venv and installs dependencies^).
  exit /b 1
)

if not exist "frontend\dist\index.html" (
  echo [ERROR] Production frontend build missing: frontend\dist\index.html
  echo Build it manually first ^(this launcher downloads/builds nothing^):
  echo   cd frontend ^&^& npm ci ^&^& npm run build
  exit /b 1
)

for %%f in (
  "models\regression\best_model.joblib"
  "models\classification\best_model.joblib"
  "models\images\best_model.joblib"
) do (
  if not exist %%f (
    echo [ERROR] Required approved legacy model artifact missing: %%f
    echo Legacy functionality is preserved by this launcher; restore the artifact
    echo from the approved staging location. See docs\A6_CP07_LOCAL_IMPORT_RUNBOOK.md.
    exit /b 1
  )
)

if /i not "%ECOVISION_ENABLE_NEURAL_KNOWLEDGE%"=="true" goto :ready
echo.
echo === Neural knowledge mode REQUESTED for this launch ===
echo Checking staged A6 artifacts...
for %%f in (
  "%ECOVISION_NEURAL_ARTIFACT_DIR%\metadata.json"
  "%ECOVISION_NEURAL_ARTIFACT_DIR%\best_model.pt"
  "%ECOVISION_NEURAL_ARTIFACT_DIR%\artifact_manifest.json"
  "%ECOVISION_NEURAL_INDEX_DIR%\cases.jsonl"
  "%ECOVISION_NEURAL_INDEX_DIR%\case_embeddings.npz"
  "%ECOVISION_NEURAL_POLICY_PATH%"
) do (
  if not exist %%f (
    echo [ERROR] Missing staged A6 artifact: %%f
    echo Stage the genuine externally verified artifacts first; see
    echo docs\A6_CP07_LOCAL_IMPORT_RUNBOOK.md. Nothing was downloaded or created.
    exit /b 1
  )
)
for %%P in ("%ECOVISION_NEURAL_POLICY_PATH%") do set "A6_POLICY_DIR=%%~dpP"
if not exist "%A6_POLICY_DIR%validation_report.json" (
  echo [ERROR] Missing sibling validation_report.json beside the policy file:
  echo   "%A6_POLICY_DIR%validation_report.json"
  echo The policy evidence is verified against this exact sibling report at load.
  exit /b 1
)
".venv\Scripts\python.exe" -c "import torch, torchvision, numpy, PIL, sklearn" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Neural dependencies are not installed in .venv ^(torch/torchvision^).
  echo Install them explicitly ^(the legacy app needs no PyTorch^):
  echo   .venv\Scripts\python.exe -m pip install -r requirements-neural.txt -c constraints.txt
  echo This launcher downloads nothing automatically.
  exit /b 1
)
if defined ECOVISION_LOCAL_PLANT_DATASET_DIR (
  if not exist "%ECOVISION_LOCAL_PLANT_DATASET_DIR%" (
    echo [WARN] ECOVISION_LOCAL_PLANT_DATASET_DIR does not exist: "%ECOVISION_LOCAL_PLANT_DATASET_DIR%"
    echo Case thumbnails will be unavailable; inference itself does not need it.
  )
)
:ready

echo.
echo === Starting EcoVision Local Demo ===
echo Web App:  http://%ECOVISION_HOST%:%ECOVISION_PORT%/
echo API Docs: http://%ECOVISION_HOST%:%ECOVISION_PORT%/docs
if /i "%ECOVISION_ENABLE_NEURAL_KNOWLEDGE%"=="true" (
  echo Neural:   ENABLED for this launch ^(opt-in^). Policy activation is unchanged:
  echo           an unreviewed/disabled candidate still fails closed at R2.
) else (
  echo Neural:   OFF ^(default^). Set ECOVISION_A6_NEURAL_MODE=true to opt in.
)
echo Press Ctrl+C to stop.
echo.

".venv\Scripts\python.exe" -m uvicorn backend.main:app --host %ECOVISION_HOST% --port %ECOVISION_PORT%
exit /b %ERRORLEVEL%
