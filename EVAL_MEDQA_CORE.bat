@echo off
cd /d "%~dp0"
call run.bat eval-medqa-core
echo.
echo Done - runs\medqa_eval_v6-live.json and runs\medqa_eval_base.json
pause
