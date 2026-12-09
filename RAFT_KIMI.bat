@echo off
cd /d "%~dp0"
call run.bat raft-kimi 3000
echo.
echo Done - next: TRAIN_RAFT.bat (4070 Ti)
pause
