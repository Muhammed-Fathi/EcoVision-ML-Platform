@echo off
setlocal DisableDelayedExpansion
call "%~dp0_common.bat"
if errorlevel 1 goto :fail
if not exist "%REPO%\.venv\Scripts\activate.bat" (
    echo [ERROR] Run 02_Setup_EcoVision.bat first.
    goto :fail
)
call "%REPO%\.venv\Scripts\activate.bat"
if errorlevel 1 goto :fail
echo Project: "%REPO%"
python --version
echo Type code . to open VS Code if its CLI is installed.
echo For Jupyter, select .venv\Scripts\python.exe as the kernel.
echo Type exit to close the activated shell.
cmd /k
exit /b 0
:fail
pause
exit /b 1
