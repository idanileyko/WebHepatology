@echo off
cd /d "%~dp0"
call run.bat smoke-v6
echo.
echo Look at logs\smoke-v6.log for s/it and VRAM. If under ~40 s/it, run TRAIN_V6.bat overnight.
pause
