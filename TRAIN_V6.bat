@echo off
cd /d "%~dp0"
call run.bat train-v6
echo.
echo Done - adapter v6 in medical-model-output-v6\lora-adapter (v5 untouched in medical-model-output\lora-adapter)
pause
