@echo off
cd /d "%~dp0"
call run.bat train-v5
echo.
echo Done - adapter v5 in medical-model-output\lora-adapter (v4 kept in lora-adapter-v4-acc71). Next: QUERY_CONSULT.bat
pause
