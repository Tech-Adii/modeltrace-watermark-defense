@echo off
setlocal
cd /d "%~dp0"
title API Response Watermark Demo
set "DAWN_DEMO_API_URL=http://127.0.0.1:8012"
if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment was not found.
    pause
    exit /b 1
)
if /i "%~1"=="--check" (
    ".venv\Scripts\python.exe" -m watermark.dawn_tools
    if errorlevel 1 exit /b 1
    exit /b 0
)
".venv\Scripts\python.exe" -m watermark.dawn_tools --check-ports
if errorlevel 1 (
    pause
    exit /b 1
)
start "API Watermark - LIVE REQUESTS" cmd /k ".venv\Scripts\python.exe -u -m uvicorn watermark.dawn_demo_api:app --host 127.0.0.1 --port 8012 --no-access-log"
".venv\Scripts\python.exe" -m watermark.dawn_tools --wait-url http://127.0.0.1:8012/health
if errorlevel 1 (
    pause
    exit /b 1
)
start "API Watermark - Dashboard" /min cmd /k ".venv\Scripts\python.exe -m streamlit run dashboard\dawn_demo_app.py --server.address 127.0.0.1 --server.port 8506 --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal"
".venv\Scripts\python.exe" -m watermark.dawn_tools --wait-url http://127.0.0.1:8506/_stcore/health
if errorlevel 1 (
    pause
    exit /b 1
)
start "" "http://127.0.0.1:8506"
echo.
echo One dashboard is open. It uses saved models; no training runs during the demo.
if "%DAWN_DEMO_WALKTHROUGH%"=="1" (
    echo Original Model: send one photo, then the batch, to see the alert and marked replies.
    echo Copied Model: check a photo from the earlier saved experiment, then check all saved photos.
) else (
    echo 1. API Replies: send one photo or a batch, then inspect the reply.
    echo 2. Test a Model: choose a gallery photo or upload your own to compare predictions.
    echo 3. Check for Copying: run the watermark check and download the report.
)
echo Keep LIVE REQUESTS visible to show the copier's API calls and the owner checks.
echo Close both API Watermark service windows when finished.
pause
