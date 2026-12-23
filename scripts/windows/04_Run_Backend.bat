@echo off
setlocal DisableDelayedExpansion
call "%~dp0_common.bat"
if errorlevel 1 goto :fail
if not exist "%VENV_PY%" (
    echo [ERROR] Run 02_Setup_EcoVision.bat first.
    goto :fail
)
set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false"
set "ECOVISION_A6_NEURAL_MODE=false"
set "ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false"
echo Backend API: http://127.0.0.1:8000/api/v1/
echo Swagger UI:  http://127.0.0.1:8000/docs
echo Press Ctrl+C to stop. Do not run the full launcher at the same time.
"%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto :fail
exit /b 0
:fail
echo [FAILED] See the message above.
pause
exit /b 1
