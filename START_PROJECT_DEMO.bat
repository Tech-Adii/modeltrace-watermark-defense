@echo off
setlocal
set "DAWN_DEMO_WALKTHROUGH=1"
call "%~dp0START_API_WATERMARK_DEMO.bat" %*
exit /b %errorlevel%
