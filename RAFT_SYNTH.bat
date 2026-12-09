@echo off
cd /d "%~dp0"
call run.bat raft-synth 1500
echo.
echo Done - data\raft_synth.jsonl (multi-source structured answers). Next: TRAIN_RAFT.bat
pause
