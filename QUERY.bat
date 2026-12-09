@echo off
cd /d "%~dp0"
call run.bat query
echo.
echo Done - output also saved to logs\query.log and runs\
pause
