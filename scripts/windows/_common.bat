@echo off
REM Called by the launchers. Do NOT run this file directly.
REM Keep delayed expansion OFF to support paths containing exclamation marks.
set "OFFICIAL_URL=https://github.com/Muhammed-Fathi/EcoVision-ML-Platform.git"
set "REPO="
if defined ECOVISION_PROJECT_DIR (
    set "REPO=%ECOVISION_PROJECT_DIR%"
)
if not defined REPO if exist "%~dp0backend\main.py" set "REPO=%~dp0."
if not defined REPO if exist "%~dp0..\..\backend\main.py" if exist "%~dp0..\..\scripts\setup_web.bat" set "REPO=%~dp0..\.."
if not defined REPO set "REPO=%~dp0EcoVision-ML-Platform"
for %%D in ("%REPO%") do set "REPO=%%~fD"
set "VENV_PY=%REPO%\.venv\Scripts\python.exe"
if /i "%~1"=="get" exit /b 0
if not exist "%REPO%\scripts\setup_web.bat" goto :missing
if not exist "%REPO%\backend\main.py" goto :missing
if not exist "%REPO%\frontend\package.json" goto :missing
cd /d "%REPO%"
if errorlevel 1 exit /b 1
exit /b 0
:missing
echo [ERROR] EcoVision project not found: "%REPO%"
echo Run 01_Get_EcoVision.bat first, or set ECOVISION_PROJECT_DIR.
exit /b 1
