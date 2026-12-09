@echo off
cd /d "%~dp0"
set LORA_DIR=%~dp0medical-model-output-v6\lora-adapter
set CUDA_VISIBLE_DEVICES=0
for /f "usebackq tokens=1,* delims==" %%a in ("secrets.env") do set "%%a=%%b"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe eval_consult.py --n 100 2>&1 | powershell -NoProfile -Command "$input ^| Tee-Object -FilePath logs\consult-eval-v6.log"
echo.
echo Done - runs\consult_eval_v6.json
pause
