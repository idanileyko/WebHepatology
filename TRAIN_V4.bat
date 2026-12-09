@echo off
cd /d "%~dp0"
call run.bat train-v4
echo.
echo Done - adapter v4 in medical-model-output\lora-adapter
pause
