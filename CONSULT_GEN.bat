@echo off
cd /d "%~dp0"
call run.bat consult-gen 1500
call run.bat consult-eval-gen 100
echo.
echo Done - data\consult.jsonl (train) + data\consult_eval.jsonl (held-out). Next: TRAIN_V5.bat
pause
