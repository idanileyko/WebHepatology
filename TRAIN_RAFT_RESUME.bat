@echo off
cd /d "%~dp0"
call run.bat train-raft-resume
echo.
echo Done - adapter in medical-model-output\lora-adapter
pause
