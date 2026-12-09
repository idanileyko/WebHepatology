@echo off
cd /d "%~dp0"
call run.bat consult-eval 100
echo.
echo Done - runs\consult_eval_lora.json vs runs\consult_eval_base.json
pause
