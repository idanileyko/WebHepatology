@echo off
REM One-click runner. Double-click for setup, or from a terminal:
REM   run.bat setup                      install venv + torch cu128 + deps, check GPUs
REM   run.bat ingest "glioblastoma"      pull PubMed/CT.gov/OpenTargets -> Qdrant
REM   run.bat smoke                      10-min training smoke test
REM   run.bat train                      full QLoRA run
REM   run.bat query "your question"      RAG answer with citations
REM   run.bat stats                      what's in the vector DB
REM Everything is logged to logs\<step>.log
cd /d "%~dp0"
if "%~1"=="" (set STEP=setup) else (set STEP=%~1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -Step %STEP% -Arg "%~2"
if "%~1"=="" pause
