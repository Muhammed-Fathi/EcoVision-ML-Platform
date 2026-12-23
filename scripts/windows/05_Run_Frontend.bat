@echo off
setlocal DisableDelayedExpansion
call "%~dp0_common.bat"
if errorlevel 1 goto :fail
where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] npm is not available. Run setup after installing Node.js.
    goto :fail
)
if not exist "%REPO%\frontend\node_modules\.bin\vite.cmd" (
    echo [ERROR] Frontend dependencies missing. Run 02_Setup_EcoVision.bat.
    goto :fail
)
cd /d "%REPO%\frontend"
if errorlevel 1 goto :fail
set "VITE_API_PROXY_TARGET=http://127.0.0.1:8000"
set "VITE_DEV_HOST=127.0.0.1"
set "VITE_ALLOWED_HOSTS="
echo Frontend: http://127.0.0.1:5173/
echo API proxy: /api -^> http://127.0.0.1:8000
echo Keep 04_Run_Backend.bat running in a separate terminal.
echo Press Ctrl+C to stop.
call npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
if errorlevel 1 goto :fail
exit /b 0
:fail
echo [FAILED] See the message above.
pause
exit /b 1
