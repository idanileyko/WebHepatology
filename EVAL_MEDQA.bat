@echo off
cd /d "%~dp0"
call run.bat eval-medqa
echo.
echo Done - runs\medqa_eval_v6-live.json and runs\medqa_eval_base.json
pause
