@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe rag_query.py --no-lora --save -q "Which compounds or molecules have evidence for improving outcomes in decompensated NASH cirrhosis and liver failure?"
echo.
echo Done (BASE model, no adapter)
pause
