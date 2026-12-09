@echo off
cd /d "%~dp0"
call run.bat oai-check
echo.
echo Results also in logs\oai-check.log and data\oai_check.json
pause
