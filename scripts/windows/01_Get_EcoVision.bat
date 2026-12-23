@echo off
setlocal DisableDelayedExpansion
REM This bootstrap is also downloadable and runnable on its own.
if not exist "%~dp0_common.bat" goto :standalone
call "%~dp0_common.bat" get
if errorlevel 1 goto :fail
goto :resolved
:standalone
set "OFFICIAL_URL=https://github.com/Muhammed-Fathi/EcoVision-ML-Platform.git"
set "REPO="
if defined ECOVISION_PROJECT_DIR set "REPO=%ECOVISION_PROJECT_DIR%"
if not defined REPO if exist "%~dp0backend\main.py" set "REPO=%~dp0."
if not defined REPO if exist "%~dp0..\..\backend\main.py" if exist "%~dp0..\..\scripts\setup_web.bat" set "REPO=%~dp0..\.."
if not defined REPO set "REPO=%~dp0EcoVision-ML-Platform"
for %%D in ("%REPO%") do set "REPO=%%~fD"
:resolved
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Install Git for Windows and reopen this terminal.
    goto :fail
)
echo Official repository: %OFFICIAL_URL%
echo Destination: "%REPO%"
if exist "%REPO%\." goto :update
if exist "%REPO%" (
    echo [ERROR] Destination is occupied by a file. Nothing overwritten.
    goto :fail
)
git clone --branch main --single-branch "%OFFICIAL_URL%" "%REPO%"
if errorlevel 1 goto :fail
goto :report
:update
if not exist "%REPO%\.git" (
    echo [ERROR] Existing folder is not a Git checkout. Nothing overwritten.
    goto :fail
)
set "ACTUAL_REMOTE="
for /f "delims=" %%R in ('git -C "%REPO%" remote get-url origin 2^>nul') do set "ACTUAL_REMOTE=%%R"
if /i "%ACTUAL_REMOTE%"=="%OFFICIAL_URL%" goto :remote_ok
if /i "%ACTUAL_REMOTE%"=="https://github.com/Muhammed-Fathi/EcoVision-ML-Platform" goto :remote_ok
echo [ERROR] origin is not the official public repository. Nothing changed.
goto :fail
:remote_ok
set "BRANCH="
for /f "delims=" %%B in ('git -C "%REPO%" symbolic-ref --short HEAD 2^>nul') do set "BRANCH=%%B"
if not "%BRANCH%"=="main" (
    echo [ERROR] Checkout is not on main. No branch switch performed.
    goto :fail
)
git -C "%REPO%" status --porcelain >nul
if errorlevel 1 goto :fail
set "DIRTY="
for /f "delims=" %%S in ('git -C "%REPO%" status --porcelain') do set "DIRTY=1"
if defined DIRTY (
    echo [ERROR] Local changes or untracked non-ignored files exist.
    echo Save or commit your work yourself first. No reset, stash or clean was run.
    goto :fail
)
choice /C YN /N /M "Fetch official main and update by fast-forward only? [Y/N] "
if errorlevel 3 goto :fail
if errorlevel 2 goto :cancel
if not errorlevel 1 goto :fail
git -C "%REPO%" fetch origin refs/heads/main
if errorlevel 1 goto :fail
git -C "%REPO%" merge-base --is-ancestor HEAD FETCH_HEAD
if errorlevel 1 (
    echo [ERROR] Local main is ahead of or diverges from remote main.
    echo Refusing update. Your local history is preserved.
    goto :fail
)
git -C "%REPO%" merge --ff-only FETCH_HEAD
if errorlevel 1 goto :fail
:report
echo.
echo [OK] Project ready at "%REPO%"
git -C "%REPO%" rev-parse HEAD
if errorlevel 1 goto :fail
echo Next: run "%REPO%\scripts\windows\02_Setup_EcoVision.bat"
pause
exit /b 0
:cancel
echo Cancelled. No fetch or merge performed.
pause
exit /b 0
:fail
echo [FAILED] See the message above.
pause
exit /b 1
