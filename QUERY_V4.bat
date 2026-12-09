@echo off
cd /d "%~dp0"
set LORA_DIR=%~dp0medical-model-output\lora-adapter-v4-acc71
call run.bat query
pause
