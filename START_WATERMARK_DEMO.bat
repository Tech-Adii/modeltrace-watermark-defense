@echo off
setlocal
cd /d "%~dp0"
title Model Watermark - Primary Demonstration
set "WATERMARK_DEMO_API_URL=http://127.0.0.1:8010"
if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment was not found.
    pause
    exit /b 1
)
if /i "%~1"=="--check" (
    ".venv\Scripts\python.exe" -m watermark.demo_tools
    if errorlevel 1 exit /b 1
    exit /b 0
)
".venv\Scripts\python.exe" -m watermark.demo_tools --check-ports
if errorlevel 1 (
    pause
    exit /b 1
)
echo Starting the real model-check API. Keep its terminal visible for the demonstration.
start "Watermark - LIVE REQUESTS" cmd /k "title Watermark - LIVE REQUESTS&& .venv\Scripts\python.exe -u -m uvicorn watermark.live_api:app --host 127.0.0.1 --port 8010"
".venv\Scripts\python.exe" -m watermark.demo_tools --wait-url http://127.0.0.1:8010/health
if errorlevel 1 (
    pause
    exit /b 1
)
start "Watermark - Dashboard" /min cmd /k ".venv\Scripts\python.exe -m streamlit run dashboard\watermark_demo_app.py --server.address 127.0.0.1 --server.port 8504 --server.headless true --browser.gatherUsageStats false"
".venv\Scripts\python.exe" -m watermark.demo_tools --wait-url http://127.0.0.1:8504/_stcore/health
if errorlevel 1 (
    pause
    exit /b 1
)
start "" "http://127.0.0.1:8504"
echo.
echo One dashboard is open. No training is performed during this demonstration.
echo Click "Run watermark check" to see the original, copied, and unrelated models.
echo "Show other demos" opens the live API traffic demo and photo uploads.
echo Close the LIVE REQUESTS and Dashboard command windows when finished.
pause
