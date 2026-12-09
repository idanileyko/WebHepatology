@echo off
cd /d "%~dp0"
set LORA_DIR=%~dp0medical-model-output-v6\lora-adapter
for /f "usebackq tokens=1,* delims==" %%a in ("secrets.env") do set "%%a=%%b"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe rag_query.py --consult --save
pause
