@echo off
setlocal enabledelayedexpansion

REM EcoVision Full-Stack Web Setup (Windows CMD — no PowerShell required)
REM Creates/reuses .venv, installs pinned Python and Node dependencies,
REM builds frontend/dist, and verifies all three accepted model artifacts.

cd /d "%~dp0\.."
set "REPO_ROOT=%CD%"
echo === EcoVision Web Setup (Windows CMD) ===
echo Repo root: %REPO_ROOT%

REM 1. Locate Python 3.11.x
set "PY_CMD="
where py >nul 2>&1
if %ERRORLEVEL%==0 (
  py -3.11 --version >nul 2>&1
  if !ERRORLEVEL!==0 set "PY_CMD=py -3.11"
)
if not defined PY_CMD (
  where python >nul 2>&1
  if !ERRORLEVEL!==0 set "PY_CMD=python"
)
if not defined PY_CMD (
  echo [ERROR] Python 3.11.x was not found on PATH. Install Python 3.11.9 and re-run.
  exit /b 1
)

for /f "tokens=2 delims= " %%v in ('%PY_CMD% --version 2^>^&1') do set "PY_VER=%%v"
echo Python detected: %PY_VER%
echo %PY_VER% | findstr /b "3.11." >nul
if errorlevel 1 (
  echo [ERROR] Python 3.11.x is required, found %PY_VER%.
  exit /b 1
)

REM 2. Verify Node.js (>=20) and npm (>=10)
where node >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Node.js was not found on PATH. Install Node.js 20 LTS or newer and re-run.
  exit /b 1
)
where npm >nul 2>&1
if errorlevel 1 (
  echo [ERROR] npm was not found on PATH. Install Node.js 20 LTS or newer and re-run.
  exit /b 1
)
for /f "delims=" %%v in ('node -v') do set "NODE_VER=%%v"
for /f "delims=" %%v in ('npm -v') do set "NPM_VER=%%v"
echo Node detected: %NODE_VER%  npm: %NPM_VER%

node -e "const maj=parseInt(process.versions.node.split('.')[0],10); if(maj<20) process.exit(1);"
if errorlevel 1 (
  echo [ERROR] Node.js >= 20 is required, found %NODE_VER%.
  exit /b 1
)

REM 3. Create or reuse .venv
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment at .venv ...
  %PY_CMD% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment .venv.
    exit /b 1
  )
) else (
  echo Reusing existing virtual environment at .venv
)

set "VENV_PY=.venv\Scripts\python.exe"

REM 4. Install Python dependencies (pinned with constraints.txt)
echo Installing Python dependencies ...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%VENV_PY%" -m pip install -r requirements.txt -c constraints.txt
if errorlevel 1 (
  echo [ERROR] Failed to install Python dependencies.
  exit /b 1
)

echo Running pip check ...
"%VENV_PY%" -m pip check
if errorlevel 1 (
  echo [ERROR] pip check reported broken dependencies.
  exit /b 1
)

REM 5. Install frontend dependencies reproducibly (skip Playwright CDN browser download)
echo Installing frontend dependencies via npm ci ...
pushd frontend
set "PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1"
call npm ci --no-audit --no-fund
if errorlevel 1 (
  popd
  echo [ERROR] npm ci failed in frontend\.
  exit /b 1
)

echo Building production frontend (frontend\dist) ...
call npm run build
if errorlevel 1 (
  popd
  echo [ERROR] Frontend production build failed.
  exit /b 1
)
popd

REM 6. Verify accepted model artifact SHA-256 hashes and byte sizes
echo Verifying accepted model artifacts ...
"%VENV_PY%" -c "from backend.services.artifacts import ArtifactRegistry; r=ArtifactRegistry(verify_hashes=True); r.initialize(); bad=[p for p,s in r.get_all_statuses().items() if not s.ready]; print('Artifacts OK:', list(r.get_all_statuses().keys())) if not bad else (print('ARTIFACT ERRORS:', {p:r.get_status(p).errors for p in bad}) or exit(1))"
if errorlevel 1 (
  echo [ERROR] One or more accepted model artifacts failed verification.
  exit /b 1
)

echo.
echo === EcoVision Setup Complete ===
echo Next step: run scripts\run_web.bat to launch http://127.0.0.1:8000
echo Optional (image tests): .venv\Scripts\python.exe scripts\fetch_verified_image_samples.py
exit /b 0
