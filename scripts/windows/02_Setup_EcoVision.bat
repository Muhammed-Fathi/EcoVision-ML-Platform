@echo off
setlocal DisableDelayedExpansion
call "%~dp0_common.bat"
if errorlevel 1 goto :fail
if "%~1"=="" goto :mode_ok
if /i "%~1"=="--neural" goto :mode_ok
echo Usage: 02_Setup_EcoVision.bat [--neural]
goto :fail
:mode_ok
echo Project: "%REPO%"
echo Setup creates/reuses .venv, installs dependencies, builds the frontend,
echo and verifies the three approved classical model artifacts.
echo Internet access is required for Python and Node packages.
call "%REPO%\scripts\setup_web.bat"
if errorlevel 1 goto :fail
if /i not "%~1"=="--neural" goto :done
echo Installing optional neural dependencies only...
"%VENV_PY%" -m pip install -r requirements-neural.txt -c constraints.txt
if errorlevel 1 goto :fail
"%VENV_PY%" -m pip check
if errorlevel 1 goto :fail
"%VENV_PY%" -c "import torch, torchvision; print('Neural imports: OK',torch.__version__,torchvision.__version__)"
if errorlevel 1 goto :fail
echo Neural packages installed. No model, index, dataset or policy downloaded.
:done
echo.
echo [OK] Setup complete. Run 03_Run_Full.bat.
pause
exit /b 0
:fail
echo [FAILED] Setup stopped. Resolve the error above and retry.
pause
exit /b 1
