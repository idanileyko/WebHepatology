@echo off
cd /d "%~dp0"
call run.bat train-raft
echo.
echo Done - adapter in medical-model-output\lora-adapter (now RAG-ready; run.bat query uses it automatically)
pause
