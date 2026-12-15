@echo off
setlocal

REM EcoVision Single-Port Production Launcher (Windows CMD — no PowerShell required)
REM Serves the compiled React frontend (frontend\dist) and FastAPI REST API (/api/v1)
REM together at http://127.0.0.1:8000 without needing a Node.js dev server.

cd /d "%~dp0\.."

if not defined ECOVISION_HOST set "ECOVISION_HOST=127.0.0.1"
if not defined ECOVISION_PORT set "ECOVISION_PORT=8000"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment missing: .venv\Scripts\python.exe
  echo Run scripts\setup_web.bat first.
  exit /b 1
)

if not exist "frontend\dist\index.html" (
  echo [ERROR] Production frontend build missing: frontend\dist\index.html
  echo Run scripts\setup_web.bat first or build the frontend manually.
  exit /b 1
)

for %%f in (
  "models\regression\best_model.joblib"
  "models\classification\best_model.joblib"
  "models\images\best_model.joblib"
) do (
  if not exist %%f (
    echo [ERROR] Required approved model artifact missing: %%f
    exit /b 1
  )
)

echo.
echo === Starting EcoVision Production Web Application ===
echo Web App:  http://%ECOVISION_HOST%:%ECOVISION_PORT%/
echo API Docs: http://%ECOVISION_HOST%:%ECOVISION_PORT%/docs
echo Press Ctrl+C to stop.
echo.

".venv\Scripts\python.exe" -m uvicorn backend.main:app --host %ECOVISION_HOST% --port %ECOVISION_PORT%
exit /b %ERRORLEVEL%
