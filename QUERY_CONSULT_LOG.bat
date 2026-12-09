@echo off
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
echo Smoke test - loads the model (60-90s) then answers one canned case. Output also in logs\query-consult.log
.venv\Scripts\python.exe -u rag_query.py --consult --save -q "58M decompensated NASH cirrhosis, ascites, recurrent grade 2 HE on lactulose. Add rifaximin, and what else changes management?" --answers "MELD 19, Child-Pugh B9, Cr 1.5 up from 1.0, Na 129, on furosemide 40 and spironolactone 100, no beta-blocker, paracentesis PMN 90, no GI bleed, EtOH abstinent 2 years." > logs\query-consult.log 2>&1
type logs\query-consult.log
pause
