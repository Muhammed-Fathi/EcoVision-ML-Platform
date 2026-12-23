@echo off
setlocal DisableDelayedExpansion
call "%~dp0_common.bat"
if errorlevel 1 goto :fail
set "ECOVISION_HOST=127.0.0.1"
set "ECOVISION_PORT=8000"
set "ECOVISION_A6_NEURAL_MODE=false"
set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false"
set "ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false"
if "%~1"=="" goto :launch
if /i not "%~1"=="--neural" goto :usage
set "ECOVISION_A6_NEURAL_MODE=true"
echo [INFO] Neural mode requires approved external artifacts and optional dependencies.
echo It does not approve or activate a policy.
:launch
echo Web app:  http://127.0.0.1:8000/
echo API docs: http://127.0.0.1:8000/docs
echo Open these URLs once Uvicorn starts.
call "%REPO%\scripts\run_a6_demo.bat"
if errorlevel 1 goto :fail
exit /b 0
:usage
echo Usage: 03_Run_Full.bat [--neural]
:fail
echo [FAILED] Server did not launch successfully or exited with an error.
pause
exit /b 1
