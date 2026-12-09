@echo off
cd /d "%~dp0"
call run.bat consult-eval-gen 100
echo.
echo Done - data\consult_eval.jsonl (held-out, seed 7). Next: CONSULT_EVAL.bat
pause
